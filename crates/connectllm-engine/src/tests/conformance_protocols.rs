use super::dummy_transport;
use crate::auth::{BearerAuthSigner, NoAuthSigner};
use crate::protocols::anthropic::AnthropicStreamDecoder;
use crate::protocols::gemini::GeminiStreamDecoder;
use crate::protocols::local::LmStudioStreamDecoder;
use crate::protocols::open_responses::OpenResponsesStreamDecoder;
use crate::protocols::openai_chat::OpenAiChatStreamDecoder;
use crate::protocols::{
    AnthropicAdapter, BedrockConverseAdapter, GeminiAdapter, LmStudioLifecycle, OllamaLifecycle,
    OpenAiChatAdapter, OpenResponsesAdapter,
};
use connectllm_core::{
    CacheControl, CallContext, ChatRequest, ContentBlock, DegradationPolicy, EmbeddingRequest,
    EmbeddingTask, FinishReason, McpServerConfig, MediaKind, MediaSource, Message, OpaqueToken,
    ReasoningBlock, ReasoningConfig, ReasoningEffort, ResponseFormat, Role, StreamAccumulator,
    ToolChoice, ToolDefinition, ToolResultContent, TrustedHostPolicy,
};
use serde_json::json;
use std::sync::Arc;

fn dummy_signer(host: &str) -> Arc<dyn connectllm_core::AuthSigner> {
    Arc::new(BearerAuthSigner::new(
        "test-token",
        TrustedHostPolicy::https_hosts([host]),
    ))
}

#[test]
fn open_responses_roundtrips_encrypted_reasoning_and_parses_stream() {
    let adapter = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );

    let ctx = CallContext::pinned("openai", "gpt-5.4-mini");
    let req = ChatRequest::new(
        "gpt-5.4-mini",
        vec![
            Message::system("Judge strictly."),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.summary = vec!["Initial thought".into()];
                        block.signature = Some(OpaqueToken::new("open_responses", "enc_prev_001"));
                        block
                    }),
                    ContentBlock::ToolUse {
                        id: "call_1".into(),
                        name: "score".into(),
                        input: json!({"v": 1}),
                        provider_item_id: Some("fc_1".into()),
                        extra: Default::default(),
                    },
                ],
            ),
            Message::tool_result("call_1", "{\"ok\":true}"),
        ],
    )
    .with_previous_response_id("resp_prev")
    .with_cache_affinity("rubric-v1")
    .with_logprobs(2)
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::High);
        reasoning.include_thoughts = Some(true);
        reasoning
    })
    .with_response_format(ResponseFormat::JsonSchema {
        name: "JudgeOut".into(),
        description: Some("Rubric score".into()),
        schema: json!({
            "type": "object",
            "properties": { "score": { "type": "integer" } }
        }),
        strict: true,
    });

    let (body, warnings) = adapter.build_request_body(&ctx, &req, false).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(body["instructions"], "Judge strictly.");
    assert_eq!(body["previous_response_id"], "resp_prev");
    assert_eq!(body["prompt_cache_key"], "rubric-v1");
    assert_eq!(body["top_logprobs"], 2);
    assert_eq!(
        body["text"]["format"]["schema"]["additionalProperties"],
        false
    );
    assert_eq!(
        body["text"]["format"]["schema"]["required"],
        json!(["score"])
    );

    // Ensure encrypted reasoning item survived into `input`.
    let input = body["input"].as_array().unwrap();
    assert_eq!(input[0]["type"], "reasoning");
    assert_eq!(input[0]["encrypted_content"], "enc_prev_001");
    assert_eq!(input[1]["type"], "function_call");
    assert_eq!(input[2]["type"], "function_call_output");

    // Stream decoding fixture
    let sse = include_bytes!("fixtures/open_responses_stream.sse");
    let mut dec = OpenResponsesStreamDecoder::new(
        "openai".into(),
        "gpt-5.4-mini".into(),
        Some("req_or_1".into()),
        Vec::new(),
    );
    let mut acc = StreamAccumulator::new();
    for chunk in sse.chunks(17) {
        for ev in dec.push_bytes(chunk) {
            acc.push(&ev.unwrap());
        }
    }
    for ev in dec.finish() {
        acc.push(&ev.unwrap());
    }
    let resp = acc.finish();
    assert_eq!(resp.text(), "Result ready");
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(resp.usage.cached_input_tokens, Some(64));
    assert_eq!(resp.usage.reasoning_tokens, Some(15));
    assert_eq!(
        resp.reasoning_blocks()[0]
            .signature
            .as_ref()
            .map(|s| s.value.as_str()),
        Some("enc_abc_123")
    );
    assert_eq!(resp.tool_uses()[0].1, "score_row");
    assert_eq!(resp.tool_uses()[0].2["score"], 5);
}

#[test]
fn openai_chat_parses_logprobs_reasoning_and_embeddings() {
    let adapter = OpenAiChatAdapter::new(
        "openai-chat",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );

    let json_resp = br#"{
        "id": "chatcmpl-9",
        "model": "deepseek-r1",
        "system_fingerprint": "fp_42",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "reasoning_content": "Let me verify.",
                "content": "42"
            },
            "logprobs": {
                "content": [{
                    "token": "42",
                    "logprob": -0.02,
                    "top_logprobs": [{"token": "42", "logprob": -0.02}]
                }]
            }
        }],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 32},
            "completion_tokens_details": {"reasoning_tokens": 8}
        }
    }"#;

    let parsed = adapter
        .parse_response(json_resp, Some("req_9".into()), 25, Vec::new())
        .unwrap();
    assert_eq!(parsed.text(), "42");
    assert_eq!(parsed.reasoning_text().as_deref(), Some("Let me verify."));
    assert_eq!(parsed.logprobs.len(), 1);
    assert_eq!(parsed.logprobs[0].token, "42");
    assert_eq!(parsed.usage.cached_input_tokens, Some(32));
    assert_eq!(parsed.usage.reasoning_tokens, Some(8));
    assert_eq!(parsed.meta.model_fingerprint.as_deref(), Some("fp_42"));

    // SSE multi-chunk decoding
    let sse = concat!(
        "data: {\"id\":\"c1\",\"model\":\"qwen3\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm \"}}]}\n\n",
        "data: {\"id\":\"c1\",\"model\":\"qwen3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n",
        "data: {\"id\":\"c1\",\"model\":\"qwen3\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n"
    );
    let mut dec = OpenAiChatStreamDecoder::new("vllm".into(), "qwen3".into(), None, Vec::new());
    let mut acc = StreamAccumulator::new();
    for chunk in sse.as_bytes().chunks(13) {
        for ev in dec.push_bytes(chunk) {
            acc.push(&ev.unwrap());
        }
    }
    for ev in dec.finish() {
        acc.push(&ev.unwrap());
    }
    let stream_resp = acc.finish();
    assert_eq!(stream_resp.reasoning_text().as_deref(), Some("hmm "));
    assert_eq!(stream_resp.text(), "ok");

    // Embeddings ordering
    let emb_json = br#"{
        "model": "text-embedding-3-small",
        "data": [
            {"index": 1, "embedding": [0.4, 0.5]},
            {"index": 0, "embedding": [0.1, 0.2]}
        ],
        "usage": {"prompt_tokens": 6}
    }"#;
    let emb = adapter
        .parse_embeddings_response(emb_json, None, 10)
        .unwrap();
    assert_eq!(emb.dimensions, 2);
    assert_eq!(emb.embeddings[0], vec![0.1, 0.2]);
    assert_eq!(emb.embeddings[1], vec![0.4, 0.5]);
}

#[test]
fn anthropic_roundtrips_thinking_signatures_cache_and_emulated_schema() {
    let adapter = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    );

    let req = ChatRequest::new(
        "claude-sonnet-4-6",
        vec![
            Message::system("System rubric").with_cache_control(CacheControl::ephemeral_1h()),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.text = Some("Thinking trace".into());
                        block.signature = Some(OpaqueToken::new("anthropic", "sig_1"));
                        block
                    }),
                    ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.signature = Some(OpaqueToken::new("anthropic", "redacted_1"));
                        block.redacted = true;
                        block
                    }),
                ],
            ),
            Message::user("Score this row"),
        ],
    )
    .with_response_format(ResponseFormat::JsonSchema {
        name: "EmitVerdict".into(),
        description: Some("Structured verdict".into()),
        schema: json!({
            "type": "object",
            "properties": { "pass": { "type": "boolean" } },
            "required": ["pass"]
        }),
        strict: true,
    });

    // Claude 4.x models natively support JSON schema via `output_config.format`.
    let native_ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let (native_body, native_emu_name, _) = adapter
        .build_request_body(&native_ctx, &req, false)
        .unwrap();
    assert_eq!(native_emu_name, None);
    assert_eq!(
        native_body["output_config"]["format"]["type"],
        "json_schema"
    );
    assert_eq!(native_body["system"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(native_body["messages"][0]["content"][0]["type"], "thinking");
    assert_eq!(
        native_body["messages"][0]["content"][0]["signature"],
        "sig_1"
    );
    assert_eq!(
        native_body["messages"][0]["content"][1]["type"],
        "redacted_thinking"
    );
    assert_eq!(
        native_body["messages"][0]["content"][1]["data"],
        "redacted_1"
    );

    // Emulated models reject JSON schema in Strict mode and inject a forced tool in Emulate mode.
    let emu_adapter = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    )
    .with_model_capabilities("claude-3-5-sonnet", {
        let mut caps = connectllm_core::ModelCapabilities::default();
        caps.json_schema = connectllm_core::CapabilityLevel::Emulated;
        caps
    });
    let mut emu_req = req.clone();
    emu_req.model = "claude-3-5-sonnet".into();

    let strict_ctx = CallContext::pinned("anthropic", "claude-3-5-sonnet")
        .with_degradation(DegradationPolicy::Strict);
    let err = emu_adapter
        .build_request_body(&strict_ctx, &emu_req, false)
        .unwrap_err();
    assert!(matches!(
        err,
        connectllm_core::LlmError::UnsupportedCapability { .. }
    ));

    let emu_ctx = CallContext::pinned("anthropic", "claude-3-5-sonnet")
        .with_degradation(DegradationPolicy::Emulate);
    let (body, emulated_name, _) = emu_adapter
        .build_request_body(&emu_ctx, &emu_req, false)
        .unwrap();
    assert_eq!(emulated_name.as_deref(), Some("EmitVerdict"));
    assert_eq!(body["tool_choice"]["type"], "tool");
    assert_eq!(body["tool_choice"]["name"], "EmitVerdict");

    let emulated_resp = br#"{
        "id": "msg_1",
        "model": "claude-sonnet-4-6",
        "stop_reason": "tool_use",
        "content": [
            {"type": "tool_use", "id": "tu_1", "name": "EmitVerdict", "input": {"pass": true}}
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5}
    }"#;
    let parsed = adapter
        .parse_response(
            emulated_resp,
            None,
            15,
            emulated_name.as_deref(),
            Vec::new(),
        )
        .unwrap();
    assert_eq!(parsed.finish_reason, FinishReason::Stop);
    let v: serde_json::Value = parsed.parse_json().unwrap();
    assert_eq!(v["pass"], true);

    // Anthropic SSE fixture with thinking + signature + redacted_thinking + cache usage.
    let sse = include_bytes!("fixtures/anthropic_stream.sse");
    let mut dec = AnthropicStreamDecoder::new(
        "anthropic".into(),
        "claude-sonnet-4-6".into(),
        Some("req_ant_9".into()),
        Vec::new(),
    );
    let mut acc = StreamAccumulator::new();
    for chunk in sse.chunks(19) {
        for ev in dec.push_bytes(chunk) {
            acc.push(&ev.unwrap());
        }
    }
    for ev in dec.finish() {
        acc.push(&ev.unwrap());
    }
    let resp = acc.finish();
    assert_eq!(resp.text(), "Pass");
    assert_eq!(resp.reasoning_blocks().len(), 2);
    assert_eq!(
        resp.reasoning_blocks()[0].text.as_deref(),
        Some("Evaluating rubric...")
    );
    assert_eq!(
        resp.reasoning_blocks()[0]
            .signature
            .as_ref()
            .map(|s| s.value.as_str()),
        Some("sig_ant_xyz")
    );
    assert!(resp.reasoning_blocks()[1].redacted);
    assert_eq!(resp.usage.cached_input_tokens, Some(80));
    assert_eq!(resp.usage.cache_write_tokens, Some(20));
}

#[test]
fn gemini_normalizes_schema_roundtrips_thought_signature_and_embeds() {
    let adapter = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        dummy_signer("generativelanguage.googleapis.com"),
    );

    let ctx = CallContext::pinned("gemini", "gemini-2.5-pro");
    let req = ChatRequest::new(
        "gemini-2.5-pro",
        vec![
            Message::system("Be exact."),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::Reasoning({
                    let mut block = ReasoningBlock::default();
                    block.text = Some("Step A".into());
                    block.signature = Some(OpaqueToken::new("gemini", "tsig_123"));
                    block
                })],
            ),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::text("Analyze"),
                    ContentBlock::Media {
                        extra: Default::default(),
                        kind: MediaKind::Document,
                        source: MediaSource::ProviderFileRef {
                            provider: "gemini".into(),
                            file_id: "files/doc1".into(),
                            mime_type: Some("application/pdf".into()),
                        },
                        detail: None,
                        cache_control: None,
                    },
                ],
            ),
        ],
    )
    .with_tools(vec![{
        let mut tool = ToolDefinition::new(
            "lookup",
            json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "properties": { "q": { "type": "string" } }
            }),
        );
        tool.strict = true;
        tool
    }])
    .with_logprobs(3)
    .with_response_format(ResponseFormat::JsonSchema {
        name: "Out".into(),
        description: None,
        schema: json!({
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "additionalProperties": false,
            "properties": { "label": { "type": "string", "default": "ok" } }
        }),
        strict: true,
    });

    let (body, _) = adapter.build_request_body(&ctx, &req).unwrap();
    assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be exact.");
    assert_eq!(body["contents"][0]["parts"][0]["thought"], true);
    assert_eq!(
        body["contents"][0]["parts"][0]["thoughtSignature"],
        "tsig_123"
    );
    assert_eq!(
        body["contents"][1]["parts"][1]["fileData"]["fileUri"],
        "files/doc1"
    );
    assert!(
        body["generationConfig"]["responseSchema"]
            .get("$schema")
            .is_none()
    );
    assert!(
        body["generationConfig"]["responseSchema"]
            .get("additionalProperties")
            .is_none()
    );
    assert!(
        body["generationConfig"]["responseSchema"]["properties"]["label"]
            .get("default")
            .is_none()
    );
    assert_eq!(body["generationConfig"]["responseLogprobs"], true);
    assert_eq!(body["generationConfig"]["logprobs"], 3);

    let resp_json = br#"{
        "modelVersion": "gemini-2.5-pro",
        "candidates": [{
            "finishReason": "STOP",
            "content": {
                "parts": [
                    {"thought": true, "text": "Reasoned", "thoughtSignature": "tsig_out"},
                    {"text": "{\"label\":\"clean\"}"}
                ]
            },
            "logprobsResult": {
                "chosenCandidates": [{"token": "clean", "logProbability": -0.05}],
                "topCandidates": [{"candidates": [{"token": "clean", "logProbability": -0.05}]}]
            }
        }],
        "usageMetadata": {
            "promptTokenCount": 40,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 12,
            "cachedContentTokenCount": 20
        }
    }"#;
    let parsed = adapter
        .parse_response("gemini-2.5-pro", resp_json, None, 30, Vec::new())
        .unwrap();
    assert_eq!(parsed.reasoning_text().as_deref(), Some("Reasoned"));
    assert_eq!(parsed.usage.output_tokens, 22);
    assert_eq!(parsed.usage.reasoning_tokens, Some(12));
    assert_eq!(parsed.usage.cached_input_tokens, Some(20));
    assert_eq!(parsed.logprobs.len(), 1);
    assert_eq!(parsed.logprobs[0].token, "clean");

    // Gemini SSE decoder
    let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi \"}]}}]}\n\ndata: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"there\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":2,\"candidatesTokenCount\":2}}\n\n";
    let mut dec =
        GeminiStreamDecoder::new("gemini".into(), "gemini-2.5-pro".into(), None, Vec::new());
    let mut acc = StreamAccumulator::new();
    for ev in dec.push_bytes(sse.as_bytes()) {
        acc.push(&ev.unwrap());
    }
    for ev in dec.finish() {
        acc.push(&ev.unwrap());
    }
    assert_eq!(acc.finish().text(), "Hi there");

    // Embeddings with taskType
    let embed_req = EmbeddingRequest::new(
        "gemini-embedding-001",
        vec!["doc one".into(), "doc two".into()],
    )
    .with_task(EmbeddingTask::Clustering)
    .with_dimensions(512);
    let (path, emb_body) = adapter.build_embed_request_body(&embed_req).unwrap();
    assert_eq!(path, "/models/gemini-embedding-001:batchEmbedContents");
    assert_eq!(emb_body["requests"][0]["taskType"], "CLUSTERING");
    assert_eq!(emb_body["requests"][0]["outputDimensionality"], 512);
}

#[test]
fn local_discovery_merges_ollama_tags_and_ps_and_parses_lmstudio() {
    let tags = br#"{
        "models": [
            {"name": "qwen3:8b", "details": {"quantization_level": "Q4_K_M"}},
            {"name": "nomic-embed-text:latest", "details": {"quantization_level": "F16"}}
        ]
    }"#;
    let ps = br#"{
        "models": [
            {"name": "qwen3:8b", "size_vram": 5368709120, "context_length": 32768}
        ]
    }"#;
    let ollama_models = OllamaLifecycle::parse_discovery(tags, ps).unwrap();
    assert_eq!(ollama_models.len(), 2);
    assert!(ollama_models[0].loaded);
    assert_eq!(ollama_models[0].vram_used_bytes, Some(5_368_709_120));
    assert_eq!(ollama_models[0].active_context_window, Some(32768));
    assert!(!ollama_models[1].loaded);

    let lms = br#"{
        "models": [
            {
                "key": "qwen3.5-0.8b",
                "quantization": {"name": "Q4_K_M"},
                "loaded_instances": [{"id": "inst_1", "config": {"context_length": 8192}}]
            },
            {
                "key": "llama-3.3-70b",
                "loaded_instances": []
            }
        ]
    }"#;
    let lms_models = LmStudioLifecycle::parse_models_response(lms).unwrap();
    assert_eq!(lms_models.len(), 2);
    assert!(lms_models[0].loaded);
    assert_eq!(lms_models[0].active_context_window, Some(8192));
    assert!(!lms_models[1].loaded);

    // Ensure builders compile cleanly for localhost
    let _ = NoAuthSigner::localhost();
}

#[test]
fn anthropic_merges_consecutive_tool_result_user_messages() {
    let adapter = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    );
    let req = ChatRequest::new(
        "claude-sonnet-4-6",
        vec![
            Message::user("check weather in two cities"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::ToolUse {
                        id: "toolu_1".into(),
                        name: "get_weather".into(),
                        input: json!({"city": "NYC"}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                    ContentBlock::ToolUse {
                        id: "toolu_2".into(),
                        name: "get_weather".into(),
                        input: json!({"city": "SF"}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                ],
            ),
            Message::tool_result("toolu_1", "72F"),
            Message::tool_result("toolu_2", "61F"),
        ],
    );
    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let (body, _, _) = adapter.build_request_body(&ctx, &req, false).unwrap();
    let msgs = body["messages"].as_array().unwrap();
    // user -> assistant -> single merged user (with 2 tool_result blocks)
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0]["role"], "user");
    assert_eq!(msgs[1]["role"], "assistant");
    assert_eq!(msgs[2]["role"], "user");
    let tool_blocks = msgs[2]["content"].as_array().unwrap();
    assert_eq!(tool_blocks.len(), 2);
    assert_eq!(tool_blocks[0]["type"], "tool_result");
    assert_eq!(tool_blocks[0]["tool_use_id"], "toolu_1");
    assert_eq!(tool_blocks[1]["type"], "tool_result");
    assert_eq!(tool_blocks[1]["tool_use_id"], "toolu_2");
}

#[test]
fn openai_chat_stream_emits_tool_use_end_before_message_end() {
    let sse = concat!(
        "data: {\"id\":\"chatcmpl_t\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl_t\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"NYC\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl_t\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-4o".into(), None, Vec::new());
    let mut events = Vec::new();
    for ev in dec.push_bytes(sse.as_bytes()) {
        events.push(ev.unwrap());
    }
    for ev in dec.finish() {
        events.push(ev.unwrap());
    }
    let tool_end_pos = events
        .iter()
        .position(|e| matches!(e, connectllm_core::StreamEvent::ToolUseEnd { .. }));
    let msg_end_pos = events
        .iter()
        .position(|e| matches!(e, connectllm_core::StreamEvent::MessageEnd { .. }));
    assert!(
        tool_end_pos.is_some(),
        "expected ToolUseEnd event, got {events:?}"
    );
    assert!(msg_end_pos.is_some(), "expected MessageEnd event");
    assert!(tool_end_pos.unwrap() < msg_end_pos.unwrap());
}

#[test]
fn gemini_function_response_uses_resolved_tool_name() {
    let adapter = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        dummy_signer("generativelanguage.googleapis.com"),
    );
    let req = ChatRequest::new(
        "gemini-2.5-pro",
        vec![
            Message::user("weather?"),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id: "call_42".into(),
                    name: "lookup_weather".into(),
                    input: json!({"city": "Boston"}),
                    provider_item_id: None,
                    extra: Default::default(),
                }],
            ),
            Message::tool_result("call_42", "55F"),
        ],
    );
    let ctx = CallContext::pinned("gemini", "gemini-2.5-pro");
    let (body, _) = adapter.build_request_body(&ctx, &req).unwrap();
    let contents = body["contents"].as_array().unwrap();
    assert_eq!(
        contents[2]["parts"][0]["functionResponse"]["name"],
        "lookup_weather"
    );
}

#[test]
fn sse_and_jsonl_parsers_preserve_split_multibyte_utf8() {
    use crate::protocols::SseParser;
    use crate::protocols::sse::JsonlParser;

    let text = "héllo 🌍🚀 日本語";
    let sse_raw = format!("data: {{\"text\":\"{text}\"}}\n\n");
    let mut sse = SseParser::new();
    let mut frames = Vec::new();
    for b in sse_raw.as_bytes().chunks(1) {
        frames.extend(sse.push_bytes(b).unwrap());
    }
    assert!(!sse.finish());
    assert_eq!(frames.len(), 1);
    assert!(frames[0].data.contains(text));

    let jsonl_raw = format!("{{\"msg\":\"{text}\"}}\n");
    let mut jsonl = JsonlParser::new();
    let mut lines = Vec::new();
    for b in jsonl_raw.as_bytes().chunks(1) {
        lines.extend(jsonl.push_bytes(b).unwrap());
    }
    if let Some(rest) = jsonl.finish().unwrap() {
        lines.push(rest);
    }
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains(text));
}

#[test]
fn anthropic_total_input_effort_streaming_emulated_schema_and_prompt_hint() {
    let adapter = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    );

    // 1. Effort-based thinking + automatic max_tokens > budget_tokens + Document Bytes block.
    // Claude 4.5 takes the budget form; 4.6 and later take adaptive thinking and effort.
    let req_think = ChatRequest::new(
        "claude-sonnet-4-5",
        vec![Message::new(
            Role::User,
            vec![
                ContentBlock::text("read pdf"),
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Document,
                    source: MediaSource::Bytes {
                        mime_type: "application/pdf".into(),
                        data: bytes::Bytes::from_static(b"%PDF-1.4"),
                    },
                    detail: None,
                    cache_control: None,
                },
            ],
        )],
    )
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::Medium);
        reasoning.include_thoughts = Some(true);
        reasoning
    });
    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-5");
    let (body, _, _) = adapter.build_request_body(&ctx, &req_think, false).unwrap();
    assert_eq!(body["thinking"]["budget_tokens"], 8192);
    assert!(body["max_tokens"].as_u64().unwrap() > 8192);
    assert_eq!(body["messages"][0]["content"][1]["type"], "document");
    assert_eq!(
        body["messages"][0]["content"][1]["source"]["media_type"],
        "application/pdf"
    );

    // 2. Total Input Semantics in Anthropic parse_response (100 uncached + 80 cache_read + 20 cache_write = 200)
    let raw_resp = br#"{
        "id": "msg_tot",
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "cache_creation_input_tokens": 20,
            "output_tokens": 10
        }
    }"#;
    let parsed = adapter
        .parse_response(raw_resp, None, 10, None, Vec::new())
        .unwrap();
    assert_eq!(parsed.usage.input_tokens, 200);
    assert_eq!(parsed.usage.cached_input_tokens, Some(80));
    assert_eq!(parsed.usage.cache_write_tokens, Some(20));

    // 3. Streaming emulated JSON schema turns forced tool_use deltas into TextDelta + Stop
    let emu_sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":5}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu1\",\"name\":\"EmitVerdict\",\"input\":{}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"pass\\\":true}\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    let mut dec = AnthropicStreamDecoder::new(
        "anthropic".into(),
        "claude-sonnet-4-6".into(),
        None,
        Vec::new(),
    )
    .with_emulated_tool(Some("EmitVerdict".into()));
    let mut acc = StreamAccumulator::new();
    for ev in dec.push_bytes(emu_sse.as_bytes()) {
        acc.push(&ev.unwrap());
    }
    let stream_resp = acc.finish();
    assert_eq!(stream_resp.finish_reason, FinishReason::Stop);
    assert!(stream_resp.tool_uses().is_empty());
    let parsed_val: serde_json::Value = stream_resp.parse_json().unwrap();
    assert_eq!(parsed_val["pass"], true);
}

#[test]
fn open_responses_document_and_audio_media_and_prompt_hint() {
    use connectllm_core::ModelCapabilities;

    let mut adapter = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );
    let mut caps = ModelCapabilities::default();
    caps.json_schema = connectllm_core::CapabilityLevel::BestEffort;
    adapter = adapter.with_model_capabilities("custom-best-effort", caps);

    let req = ChatRequest::new(
        "custom-best-effort",
        vec![Message::new(
            Role::User,
            vec![
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Document,
                    source: MediaSource::Url {
                        url: "https://example.com/spec.pdf".into(),
                        mime_type: Some("application/pdf".into()),
                    },
                    detail: None,
                    cache_control: None,
                },
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Audio,
                    source: MediaSource::Bytes {
                        mime_type: "audio/wav".into(),
                        data: bytes::Bytes::from_static(b"RIFF"),
                    },
                    detail: None,
                    cache_control: None,
                },
            ],
        )],
    )
    .with_response_format(ResponseFormat::JsonSchema {
        name: "HintOut".into(),
        description: None,
        schema: json!({"type":"object","properties":{"ok":{"type":"boolean"}}}),
        strict: true,
    });
    let ctx = CallContext::pinned("openai", "custom-best-effort")
        .with_degradation(DegradationPolicy::Emulate);
    let (body, _) = adapter.build_request_body(&ctx, &req, false).unwrap();
    assert_eq!(body["input"][0]["content"][0]["type"], "input_file");
    assert_eq!(
        body["input"][0]["content"][0]["file_url"],
        "https://example.com/spec.pdf"
    );
    assert_eq!(body["input"][0]["content"][1]["type"], "input_audio");
    assert!(
        body["instructions"].as_str().unwrap().contains("HintOut")
            || body["instructions"]
                .as_str()
                .unwrap()
                .contains("JSON Schema")
    );
}

#[test]
fn gemini_coalescing_tool_ids_stream_signatures_models_prefix_and_thoughts_cost() {
    use crate::protocols::gemini::GeminiStreamDecoder;
    use connectllm_core::{EmbeddingRequest, ModelPricing};

    let adapter = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        dummy_signer("generativelanguage.googleapis.com"),
    );

    // 1. Parallel Role::Tool coalescing + functionCall.id / functionResponse.id + is_error wrapping + OpenResponses fc_ filter
    let req = ChatRequest::new(
        "models/gemini-2.5-pro",
        vec![
            Message::user("Call two tools"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::ToolUse {
                        id: "tc_1".into(),
                        name: "alpha".into(),
                        input: json!({"x": 1}),
                        provider_item_id: Some("fc_should_not_pass".into()),
                        extra: Default::default(),
                    },
                    ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.signature = Some(OpaqueToken::new("gemini", "tsig_tool_2"));
                        block
                    }),
                    ContentBlock::ToolUse {
                        id: "tc_2".into(),
                        name: "beta".into(),
                        input: json!({"y": 2}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                ],
            ),
            Message::tool_result("tc_1", "ok-alpha"),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "tc_2".into(),
                    is_error: true,
                    content: vec![connectllm_core::ToolResultContent::Text {
                        text: "boom".into(),
                    }],
                    cache_control: None,
                }],
            ),
        ],
    );
    let ctx = CallContext::pinned("gemini", "models/gemini-2.5-pro");
    let (body, _) = adapter.build_request_body(&ctx, &req).unwrap();
    // Adjacent Tool messages coalesced into a single "user" contents entry (0: user, 1: model, 2: user)
    let contents = body["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 3);
    assert_eq!(contents[1]["role"], "model");
    assert_eq!(contents[1]["parts"][0]["functionCall"]["id"], "tc_1");
    assert!(contents[1]["parts"][0].get("thoughtSignature").is_none());
    assert_eq!(contents[1]["parts"][1]["thoughtSignature"], "tsig_tool_2");
    assert_eq!(contents[2]["role"], "user");
    assert_eq!(contents[2]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(contents[2]["parts"][0]["functionResponse"]["id"], "tc_1");
    assert_eq!(contents[2]["parts"][0]["functionResponse"]["name"], "alpha");
    assert_eq!(contents[2]["parts"][1]["functionResponse"]["id"], "tc_2");
    assert_eq!(contents[2]["parts"][1]["functionResponse"]["name"], "beta");
    assert_eq!(
        contents[2]["parts"][1]["functionResponse"]["response"]["error"],
        "boom"
    );

    // 2. Embed normalizes models/ prefix cleanly
    let (embed_path, embed_body) = adapter
        .build_embed_request_body(&EmbeddingRequest::new(
            "models/gemini-embedding-001",
            vec!["hello".into()],
        ))
        .unwrap();
    assert_eq!(embed_path, "/models/gemini-embedding-001:embedContent");
    assert_eq!(embed_body["model"], "models/gemini-embedding-001");

    // 3. parse_response reads functionCall.id, maps promptFeedback.blockReason -> ContentFiltered, and adds thoughts to output_tokens
    let resp_with_ids = br#"{
        "candidates": [{
            "finishReason": "STOP",
            "content": { "parts": [
                { "thought": true, "text": "hmm", "thoughtSignature": "tsig_reason" },
                { "functionCall": { "id": "fc_native_9", "name": "alpha", "args": {"x": 1} }, "thoughtSignature": "tsig_fc_9" },
                { "functionCall": { "name": "beta", "args": {"y": 2} }, "thoughtSignature": "tsig_fc_10" }
            ]}
        }],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 50,
            "thoughtsTokenCount": 200
        }
    }"#;
    let parsed = adapter
        .parse_response("gemini-2.5-pro", resp_with_ids, None, 10, Vec::new())
        .unwrap();
    let tools = parsed.tool_uses();
    assert_eq!(tools[0].0, "fc_native_9");
    // An id-less call gets an id unique to this response, not a bare `call_2`.
    assert!(tools[1].0.starts_with("call_") && tools[1].0.ends_with("_2"));
    assert_ne!(tools[1].0, "call_2");
    assert_eq!(parsed.usage.output_tokens, 250);
    assert_eq!(parsed.usage.reasoning_tokens, Some(200));
    let mut pricing = ModelPricing::default();
    pricing.input_micros_per_1m = 1_000_000;
    pricing.output_micros_per_1m = 10_000_000;
    // 100 in @ $1/1M = 100u + 250 out (50+200) @ $10/1M = 2500u => 2600 microdollars
    assert_eq!(parsed.usage.estimate_cost_microdollars(&pricing), 2_600);

    let blocked = adapter
        .parse_response(
            "gemini-2.5-pro",
            br#"{"promptFeedback":{"blockReason":"SAFETY"}}"#,
            None,
            5,
            Vec::new(),
        )
        .unwrap_err();
    assert!(matches!(
        blocked,
        connectllm_core::LlmError::ContentFiltered { .. }
    ));

    // 4. Streaming multi-tool thoughtSignatures travel in their own reasoning blocks without polluting reasoning block 0
    let mut dec =
        GeminiStreamDecoder::new("gemini".into(), "gemini-2.5-pro".into(), None, Vec::new());
    let mut acc = StreamAccumulator::new();
    let chunk1 = br#"data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"plan","thoughtSignature":"sig_r0"}]}}]}

"#;
    let chunk2 = br#"data: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"functionCall":{"id":"id_a","name":"t1","args":{"k":1}},"thoughtSignature":"sig_t1"},{"functionCall":{"id":"id_b","name":"t2","args":{"k":2}},"thoughtSignature":"sig_t2"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":15}}

"#;
    for ev in dec
        .push_bytes(chunk1)
        .into_iter()
        .chain(dec.push_bytes(chunk2))
        .chain(dec.finish())
    {
        acc.push(&ev.unwrap());
    }
    let streamed = acc.finish();
    assert_eq!(
        streamed.reasoning_blocks()[0]
            .signature
            .as_ref()
            .map(|s| s.value.as_str()),
        Some("sig_r0")
    );
    assert_eq!(streamed.tool_uses()[0].0, "id_a");
    assert_eq!(streamed.tool_uses()[1].0, "id_b");
    assert_eq!(streamed.usage.output_tokens, 20);
}

#[test]
fn cross_provider_edge_cases_anthropic_bedrock_openai_and_open_responses() {
    use crate::cloud_auth::AwsSigV4Signer;
    use crate::cloud_auth::StaticAwsCredentials;
    use crate::protocols::BedrockConverseAdapter;
    use crate::protocols::openai_chat::OpenAiChatStreamDecoder;
    use connectllm_core::ToolResultContent;

    // 1. Anthropic: skips empty reasoning-only msg, encodes ToolResultContent::Media, bumps max_tokens > thinking budget
    let ant = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    );
    let ant_req = ChatRequest::new(
        "claude-sonnet-4-6",
        vec![
            Message::new(
                Role::Assistant,
                vec![ContentBlock::Reasoning({
                    let mut block = ReasoningBlock::default();
                    block.text = Some("foreign thought".into());
                    block.signature = Some(OpaqueToken::new("gemini", "tsig"));
                    block
                })],
            ),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "tu_1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Media {
                        extra: Default::default(),
                        kind: MediaKind::Image,
                        source: MediaSource::Bytes {
                            mime_type: "image/png".into(),
                            data: bytes::Bytes::from_static(b"PNG"),
                        },
                    }],
                    cache_control: None,
                }],
            ),
        ],
    )
    .with_max_output_tokens(2048)
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.budget_tokens = Some(4096);
        reasoning.include_thoughts = Some(true);
        reasoning
    });
    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let (ant_body, _, ant_warns) = ant.build_request_body(&ctx, &ant_req, false).unwrap();
    assert_eq!(ant_body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(
        ant_body["messages"][0]["content"][0]["content"][0]["type"],
        "image"
    );
    assert!(ant_body["max_tokens"].as_u64().unwrap() > 4096);
    assert!(!ant_warns.is_empty());

    // 2. Bedrock: skips empty cross-provider reasoning msg + encodes ToolResultContent::Media
    let aws_creds = Arc::new(StaticAwsCredentials(crate::cloud_auth::AwsCredentials {
        access_key_id: "AKIA".into(),
        secret_access_key: connectllm_core::SecretString::from("sec"),
        session_token: None,
    }));
    let bedrock = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        Arc::new(AwsSigV4Signer::bedrock("us-east-1", aws_creds)),
    );
    let b_req = ChatRequest::new(
        "us.anthropic.claude-sonnet-4-6-v1:0",
        vec![
            Message::new(
                Role::Assistant,
                vec![ContentBlock::Reasoning({
                    let mut block = ReasoningBlock::default();
                    block.signature = Some(OpaqueToken::new("gemini", "tsig"));
                    block
                })],
            ),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "t1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Media {
                        extra: Default::default(),
                        kind: MediaKind::Document,
                        source: MediaSource::Bytes {
                            mime_type: "application/pdf".into(),
                            data: bytes::Bytes::from_static(b"%PDF"),
                        },
                    }],
                    cache_control: None,
                }],
            ),
        ],
    );
    let (b_body, _, _) = bedrock.build_converse_body(&ctx, &b_req).unwrap();
    assert_eq!(b_body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(
        b_body["messages"][0]["content"][0]["toolResult"]["content"][0]["document"]["format"],
        "pdf"
    );

    // 3. OpenAI Chat: extracts Role::User ToolResult into role="tool", encodes input_audio, deduplicates empty id continuation chunks
    let oai = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );
    let oai_req = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::User,
            vec![
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Audio,
                    source: MediaSource::Bytes {
                        mime_type: "audio/mp3".into(),
                        data: bytes::Bytes::from_static(b"ID3"),
                    },
                    detail: None,
                    cache_control: None,
                },
                ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "call_1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Text { text: "42".into() }],
                    cache_control: None,
                },
            ],
        )],
    );
    let (oai_body, _) = oai.build_request_body(&ctx, &oai_req, false).unwrap();
    assert_eq!(oai_body["messages"].as_array().unwrap().len(), 2);
    // Tool results answer the previous assistant turn, so they precede the user's own content.
    assert_eq!(oai_body["messages"][0]["role"], "tool");
    assert_eq!(oai_body["messages"][0]["tool_call_id"], "call_1");
    assert_eq!(oai_body["messages"][1]["content"][0]["type"], "input_audio");
    assert_eq!(
        oai_body["messages"][1]["content"][0]["input_audio"]["format"],
        "mp3"
    );

    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut acc = StreamAccumulator::new();
    let sse_chunks = br#"data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_x","function":{"name":"lookup","arguments":"{\"a\":"}}]}}]}

data: {"id":"1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"","function":{"arguments":"1}"}}]}}]}

data: [DONE]

"#;
    for ev in dec.push_bytes(sse_chunks).into_iter().chain(dec.finish()) {
        acc.push(&ev.unwrap());
    }
    let st_resp = acc.finish();
    assert_eq!(st_resp.tool_uses()[0].0, "call_x");
    assert_eq!(st_resp.tool_uses()[0].2["a"], 1);

    // 4. OpenResponses: filters non-fc_ provider_item_id and maps incomplete content_filter
    let or = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );
    let or_req = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "call_g".into(),
                name: "fn".into(),
                input: json!({}),
                provider_item_id: Some("tsig_gemini".into()),
                extra: Default::default(),
            }],
        )],
    );
    let (or_body, _) = or.build_request_body(&ctx, &or_req, false).unwrap();
    assert!(or_body["input"][0].get("id").is_none());
}

#[test]
fn anthropic_spec_conformance_headers_cache_thinking_and_stream_errors() {
    use connectllm_core::{CacheTtl, LlmError, ToolChoice};

    let adapter = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    )
    .with_beta_headers(vec!["interleaved-thinking-2025-05-14".into()]);

    let req_headers_check = ChatRequest::new(
        "claude-sonnet-4-6",
        vec![Message::new(
            Role::User,
            vec![
                ContentBlock::Text {
                    text: "default cache".into(),
                    cache_control: Some({
                        let mut cache = CacheControl::default();
                        cache.ttl = CacheTtl::Default;
                        cache
                    }),
                    citations: Vec::new(),
                    extra: Default::default(),
                    provider_item: Default::default(),
                },
                ContentBlock::Text {
                    text: "5m cache".into(),
                    cache_control: Some(CacheControl::ephemeral_5m()),
                    citations: Vec::new(),
                    extra: Default::default(),
                    provider_item: Default::default(),
                },
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Document,
                    source: MediaSource::ProviderFileRef {
                        provider: "anthropic".into(),
                        file_id: "file_ant_1".into(),
                        mime_type: Some("application/pdf".into()),
                    },
                    detail: None,
                    cache_control: Some(CacheControl::ephemeral_1h()),
                },
            ],
        )],
    );
    let headers = adapter.request_headers(&req_headers_check);
    assert!(
        headers
            .iter()
            .any(|(k, v)| k == "anthropic-version" && v == "2023-06-01")
    );
    let beta_val = headers
        .iter()
        .find(|(k, _)| k == "anthropic-beta")
        .map(|(_, v)| v.as_str())
        .unwrap();
    assert!(beta_val.contains("interleaved-thinking-2025-05-14"));
    // One-hour cache TTLs and the Files API are generally available: no beta flags.
    assert!(!beta_val.contains("extended-cache-ttl-2025-04-11"));
    assert!(!beta_val.contains("files-api-2025-04-14"));

    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let (hdr_body, _, _) = adapter
        .build_request_body(&ctx, &req_headers_check, false)
        .unwrap();
    assert_eq!(
        hdr_body["messages"][0]["content"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert!(
        hdr_body["messages"][0]["content"][0]["cache_control"]
            .get("ttl")
            .is_none()
    );
    assert_eq!(
        hdr_body["messages"][0]["content"][1]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"})
    );

    // Extended thinking clamps budget_tokens < 1024 to 1024, bumps max_tokens, and drops temp/top_p
    let mut req_think = ChatRequest::new("claude-sonnet-4-6", vec![Message::user("think")])
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.budget_tokens = Some(500);
            reasoning.include_thoughts = Some(true);
            reasoning
        });
    req_think.temperature = Some(0.5);
    req_think.top_p = Some(0.8);
    req_think.max_output_tokens = Some(1024);

    let (think_body, _, think_warnings) =
        adapter.build_request_body(&ctx, &req_think, false).unwrap();
    assert_eq!(think_body["thinking"]["budget_tokens"], 1024);
    assert!(think_body["max_tokens"].as_u64().unwrap() > 1024);
    assert!(think_body.get("temperature").is_none());
    assert!(think_body.get("top_p").is_none());
    assert!(think_warnings.len() >= 3);

    // Forced tool_choice + thinking: Strict errors, WarnAndDrop omits thinking
    let mut req_forced = req_think.clone();
    req_forced.tools = vec![{
        let mut tool = ToolDefinition::new("lookup", json!({"type": "object"}));
        tool.description = Some("Lookup".into());
        tool
    }];
    req_forced.tool_choice = Some(ToolChoice::Required);
    let strict_ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6")
        .with_degradation(DegradationPolicy::Strict);
    let forced_err = adapter
        .build_request_body(&strict_ctx, &req_forced, false)
        .unwrap_err();
    assert!(matches!(forced_err, LlmError::InvalidRequest { .. }));

    let warn_ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6")
        .with_degradation(DegradationPolicy::WarnAndDrop);
    let (forced_body, _, forced_warnings) = adapter
        .build_request_body(&warn_ctx, &req_forced, false)
        .unwrap();
    assert!(forced_body.get("thinking").is_none());
    assert!(!forced_warnings.is_empty());

    // Mid-stream SSE error events map accurately by error.type
    let cases = [
        ("rate_limit_error", "rate", "RateLimited"),
        ("request_too_large", "too big", "ContextOverflow"),
        ("authentication_error", "bad key", "AuthExpired"),
        ("invalid_request_error", "bad arg", "InvalidRequest"),
        ("overloaded_error", "busy", "Transient"),
    ];
    for (err_type, msg, expected) in cases {
        let sse = format!(
            "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{err_type}\",\"message\":\"{msg}\"}}}}\n\n"
        );
        let mut dec = AnthropicStreamDecoder::new(
            "anthropic".into(),
            "claude-sonnet-4-6".into(),
            None,
            Vec::new(),
        );
        let events = dec.push_bytes(sse.as_bytes());
        assert_eq!(events.len(), 1);
        let err = events.into_iter().next().unwrap().unwrap_err();
        let actual = match err {
            LlmError::RateLimited { .. } => "RateLimited",
            LlmError::ContextOverflow { .. } => "ContextOverflow",
            LlmError::AuthExpired { .. } => "AuthExpired",
            LlmError::InvalidRequest { .. } => "InvalidRequest",
            LlmError::Transient { .. } => "Transient",
            other => panic!("unexpected error variant: {other:?}"),
        };
        assert_eq!(actual, expected);
    }
}

#[test]
fn open_responses_and_gemini_spec_conformance_additions() {
    use connectllm_core::{LlmError, LogProbRequest, ToolResultContent};

    let or = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );

    // 1. OpenResponses `include` merges encrypted reasoning and logprobs without overwriting either
    let mut or_req = ChatRequest::new("gpt-5.4", vec![Message::user("hi")]).with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::High);
        reasoning.include_thoughts = Some(true);
        reasoning
    });
    or_req.logprobs = Some({
        let mut logprobs = LogProbRequest::default();
        logprobs.top_logprobs = 5;
        logprobs
    });
    let ctx = CallContext::pinned("openai", "gpt-5.4");
    let (or_body, or_warnings) = or.build_request_body(&ctx, &or_req, false).unwrap();
    assert!(or_warnings.is_empty());
    let includes: Vec<&str> = or_body["include"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(includes.contains(&"reasoning.encrypted_content"));
    assert!(includes.contains(&"message.output_text.logprobs"));

    // 2. OpenResponses stop_sequences rejected in Strict mode, warned & dropped otherwise
    let mut or_stop = ChatRequest::new("gpt-5.4", vec![Message::user("stop")]);
    or_stop.stop_sequences = vec!["HALT".into()];
    let strict_or =
        CallContext::pinned("openai", "gpt-5.4").with_degradation(DegradationPolicy::Strict);
    assert!(matches!(
        or.build_request_body(&strict_or, &or_stop, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let warn_or =
        CallContext::pinned("openai", "gpt-5.4").with_degradation(DegradationPolicy::WarnAndDrop);
    let (stop_body, stop_warnings) = or.build_request_body(&warn_or, &or_stop, false).unwrap();
    assert!(stop_body.get("stop").is_none());
    assert!(!stop_warnings.is_empty());

    // 3. OpenResponses stream response.failed classifies error.code
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let fail_sse = "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"slow down\"}}}\n\n";
    let evs = dec.push_bytes(fail_sse.as_bytes());
    assert!(matches!(evs[0], Err(LlmError::RateLimited { .. })));

    let mut dec2 =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let ctx_sse = "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"too long\"}}}\n\n";
    let evs2 = dec2.push_bytes(ctx_sse.as_bytes());
    assert!(matches!(evs2[0], Err(LlmError::ContextOverflow { .. })));

    // 4. Gemini thinkingBudget/thinkingLevel mutual exclusion + ToolResultContent::Media inlineData
    let gem = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        dummy_signer("generativelanguage.googleapis.com"),
    );
    let gem_req = ChatRequest::new(
        "gemini-2.5-pro",
        vec![
            Message::new(
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id: "call_img".into(),
                    name: "render_chart".into(),
                    input: json!({}),
                    provider_item_id: None,
                    extra: Default::default(),
                }],
            ),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "call_img".into(),
                    content: vec![ToolResultContent::Media {
                        extra: Default::default(),
                        kind: MediaKind::Image,
                        source: MediaSource::Bytes {
                            mime_type: "image/png".into(),
                            data: bytes::Bytes::from_static(b"\x89PNG"),
                        },
                    }],
                    is_error: false,
                    cache_control: None,
                }],
            ),
        ],
    )
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::High);
        reasoning.budget_tokens = Some(4096);
        reasoning.include_thoughts = Some(true);
        reasoning
    });
    let gem_ctx = CallContext::pinned("gemini", "gemini-2.5-pro");
    let (gem_body, gem_warnings) = gem.build_request_body(&gem_ctx, &gem_req).unwrap();
    let tc = &gem_body["generationConfig"]["thinkingConfig"];
    assert_eq!(tc["thinkingBudget"], 4096);
    assert!(tc.get("thinkingLevel").is_none());
    assert!(
        gem_warnings
            .iter()
            .any(|w| w.contains("thinkingLevel") || w.contains("thinkingBudget"))
    );
    let fr = &gem_body["contents"][1]["parts"][0]["functionResponse"];
    assert_eq!(fr["parts"][0]["inlineData"]["mimeType"], "image/png");
}

#[test]
fn q4_2026_anthropic_open_responses_and_gemini_specs() {
    // 1. Anthropic Claude 5.5 / 4.7+: adaptive thinking + merged output_config (effort + format) + strict tools
    let ant = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    );
    let mut ant_req = ChatRequest::new("claude-sonnet-5-5", vec![Message::user("Audit architecture")])
        .with_reasoning({ let mut reasoning = ReasoningConfig::default(); reasoning.effort = Some(ReasoningEffort::XHigh); reasoning.include_thoughts = Some(true); reasoning })
        .with_response_format(ResponseFormat::JsonSchema {
            name: "Audit".into(),
            description: None,
            schema: json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "additionalProperties": false}),
            strict: true,
        });
    ant_req.tools = vec![{
        let mut tool = ToolDefinition::new(
            "fetch_spec",
            json!({"type": "object", "properties": {"id": {"type": "string"}}}),
        );
        tool.description = Some("Fetch spec".into());
        tool.strict = true;
        tool
    }];
    let ant_ctx = CallContext::pinned("anthropic", "claude-sonnet-5-5");
    let (ant_body, ant_emu, ant_warn) = ant.build_request_body(&ant_ctx, &ant_req, false).unwrap();
    assert_eq!(ant_emu, None);
    assert!(ant_warn.is_empty());
    assert_eq!(ant_body["thinking"]["type"], "adaptive");
    assert_eq!(ant_body["output_config"]["effort"], "xhigh");
    assert_eq!(ant_body["output_config"]["format"]["type"], "json_schema");
    assert_eq!(ant_body["tools"][0]["strict"], true);

    // Passing manual budget_tokens on claude-opus-4-7 emits deprecation warning and uses adaptive
    let opus_req = ChatRequest::new("claude-opus-4-7", vec![Message::user("Solve")])
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.budget_tokens = Some(16_000);
            reasoning.include_thoughts = Some(true);
            reasoning
        });
    let opus_ctx = CallContext::pinned("anthropic", "claude-opus-4-7");
    let (opus_body, _, opus_warn) = ant.build_request_body(&opus_ctx, &opus_req, false).unwrap();
    assert_eq!(opus_body["thinking"]["type"], "adaptive");
    assert!(opus_body["thinking"].get("budget_tokens").is_none());
    assert_eq!(opus_body["output_config"]["effort"], "high");
    assert!(opus_warn.iter().any(|w| w.contains("deprecates")));

    // 2. OpenAI Responses GPT-6.x: xhigh/max, prompt_cache_options.ttl, context_management compaction, service_tier
    let or = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );
    let or_req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Compact and solve")])
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(ReasoningEffort::XHigh);
            reasoning.include_thoughts = Some(true);
            reasoning
        })
        .with_prompt_cache_retention("24h")
        .with_compact_threshold(120_000)
        .with_service_tier("priority");
    let or_ctx = CallContext::pinned("openai", "gpt-6.2-sol");
    let (or_body, or_warnings) = or.build_request_body(&or_ctx, &or_req, false).unwrap();
    assert_eq!(or_body["reasoning"]["effort"], "xhigh");
    // `prompt_cache_options.ttl` takes only `30m` or `12h`; 24 hours maps to the longer one.
    assert_eq!(or_body["prompt_cache_options"]["ttl"], "12h");
    assert!(or_warnings.iter().any(|w| w.contains("`24h`")));
    assert!(or_body.get("prompt_cache_retention").is_none());
    assert_eq!(or_body["context_management"][0]["type"], "compaction");
    assert_eq!(
        or_body["context_management"][0]["compact_threshold"],
        120_000
    );
    assert_eq!(or_body["service_tier"], "priority");

    let comp_resp = br#"{
        "id": "resp_cmp",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": [
            {"type": "compaction", "id": "cmp_1", "encrypted_content": "enc_blob_99"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}
        ],
        "usage": {"input_tokens": 50, "output_tokens": 10}
    }"#;
    let parsed_or = or.parse_response(comp_resp, None, 15, Vec::new()).unwrap();
    let cmp_tokens = parsed_or.compaction_tokens();
    assert_eq!(cmp_tokens.len(), 1);
    assert_eq!(cmp_tokens[0].value, "enc_blob_99");

    let replay_req = ChatRequest::new(
        "gpt-6.2-sol",
        vec![parsed_or.message, Message::user("Continue")],
    );
    let (replay_body, _) = or.build_request_body(&or_ctx, &replay_req, false).unwrap();
    assert_eq!(replay_body["input"][0]["type"], "compaction");
    assert_eq!(replay_body["input"][0]["id"], "cmp_1");
    assert_eq!(replay_body["input"][0]["encrypted_content"], "enc_blob_99");

    // 3. Gemini 3 & 4: responseJsonSchema preserves $ref/anyOf/additionalProperties, thinkingLevel XHIGH & MINIMAL guard
    let gem = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        dummy_signer("generativelanguage.googleapis.com"),
    );
    // XHIGH is a Gemini 4 Neon/Hydrogen level; Carbon and Argon reject it.
    let g4_req = ChatRequest::new("gemini-4-neon", vec![Message::user("Extract schema")])
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(ReasoningEffort::XHigh);
            reasoning.include_thoughts = Some(true);
            reasoning
        })
        .with_response_format(ResponseFormat::JsonSchema {
            name: "Graph".into(),
            description: None,
            schema: json!({
                "type": "object",
                "$defs": {"Node": {"type": "object"}},
                "properties": {"root": {"$ref": "#/$defs/Node"}},
                "additionalProperties": false
            }),
            strict: true,
        });
    let g4_ctx = CallContext::pinned("gemini", "gemini-4-neon");
    let (g4_body, g4_warn) = gem.build_request_body(&g4_ctx, &g4_req).unwrap();
    assert!(g4_warn.is_empty());
    assert_eq!(
        g4_body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "XHIGH"
    );
    let rjs = &g4_body["generationConfig"]["responseJsonSchema"];
    assert_eq!(rjs["additionalProperties"], false);
    assert_eq!(rjs["properties"]["root"]["$ref"], "#/$defs/Node");
    assert!(g4_body["generationConfig"].get("responseSchema").is_none());

    // Gemini 4 can't turn thinking off and rejects MINIMAL with a 400: `None` fails preflight
    // under Strict and sends the lowest level (LOW) with a warning otherwise.
    let g4_min = ChatRequest::new("gemini-4-hydrogen", vec![Message::user("Hi")]).with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::None);
        reasoning
    });
    let g4_h_ctx = CallContext::pinned("gemini", "gemini-4-hydrogen");
    assert!(gem.build_request_body(&g4_h_ctx, &g4_min).is_err());
    let g4_h_ctx = g4_h_ctx.with_degradation(connectllm_core::DegradationPolicy::WarnAndDrop);
    let (g4_min_body, g4_min_warn) = gem.build_request_body(&g4_h_ctx, &g4_min).unwrap();
    assert_eq!(
        g4_min_body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "LOW"
    );
    assert!(
        g4_min_warn
            .iter()
            .any(|w| w.contains("cannot be turned off"))
    );

    // Gemini 3 maps legacy budget_tokens to thinkingLevel (on a model that accepts MEDIUM;
    // the retired gemini-3-pro took only LOW and HIGH)
    let g3_req =
        ChatRequest::new("gemini-3.6-flash", vec![Message::user("Plan")]).with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.budget_tokens = Some(4096);
            reasoning.include_thoughts = Some(true);
            reasoning
        });
    let g3_ctx = CallContext::pinned("gemini", "gemini-3.6-flash");
    let (g3_body, g3_warn) = gem.build_request_body(&g3_ctx, &g3_req).unwrap();
    assert_eq!(
        g3_body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "MEDIUM"
    );
    assert!(
        g3_body["generationConfig"]["thinkingConfig"]
            .get("thinkingBudget")
            .is_none()
    );
    assert!(g3_warn.iter().any(|w| w.contains("deprecates")));
}

#[test]
fn lmstudio_native_chat_request_response_and_stream_decoder() {
    let adapter = LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );

    // 1. Request building: system prompt, input, previous_response_id, reasoning enum mapping
    let ctx = CallContext::pinned("lmstudio", "qwen3.5-0.8b-weight-space-programming");
    let req = ChatRequest::new(
        "qwen3.5-0.8b-weight-space-programming",
        vec![Message::user("What is your favorite color?")],
    )
    .with_system("You answer only in rhymes.")
    .with_max_output_tokens(128)
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::None);
        reasoning
    });
    let (body, warnings) = adapter.build_chat_request_body(&ctx, &req, false).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(body["model"], "qwen3.5-0.8b-weight-space-programming");
    assert_eq!(body["system_prompt"], "You answer only in rhymes.");
    assert_eq!(body["input"], "What is your favorite color?");
    assert_eq!(body["max_output_tokens"], 128);
    assert_eq!(body["reasoning"], "off");
    assert!(body.get("stream").is_none());

    // Reasoning effort maps to LM Studio's own level (`high` here), and previous_response_id
    // narrows input to the latest user turn.
    let stateful_req = ChatRequest::new(
        "qwen3.5-0.8b-weight-space-programming",
        vec![
            Message::user("Earlier turn"),
            Message::assistant("Earlier reply"),
            Message::user("Follow up"),
        ],
    )
    .with_previous_response_id("resp_prev_123")
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::High);
        reasoning
    });
    let (stateful_body, _) = adapter
        .build_chat_request_body(&ctx, &stateful_req, true)
        .unwrap();
    assert_eq!(stateful_body["input"], "Follow up");
    assert_eq!(stateful_body["previous_response_id"], "resp_prev_123");
    assert_eq!(stateful_body["reasoning"], "high");
    assert_eq!(stateful_body["stream"], true);

    // Strict mode rejects unsupported tools on native /api/v1/chat
    let tool_req = ChatRequest::new("qwen3.5-0.8b", vec![Message::user("hi")])
        .with_tools(vec![ToolDefinition::new("ping", json!({"type": "object"}))]);
    assert!(
        adapter
            .build_chat_request_body(&ctx, &tool_req, false)
            .is_err()
    );

    // 2. Non-streaming response parsing
    let resp_json = br#"{
        "model_instance_id": "qwen3.5-0.8b-weight-space-programming",
        "output": [
            {"type": "reasoning", "content": "Thinking about color rhymes."},
            {"type": "message", "content": "Blue is true, and bright as morning dew!"}
        ],
        "stats": {
            "input_tokens": 30,
            "total_output_tokens": 37,
            "reasoning_output_tokens": 12,
            "time_to_first_token_seconds": 0.02
        },
        "response_id": "resp_582058322d85a2b08528e156190ad1e0285ab52265f9e616"
    }"#;
    let parsed = adapter
        .parse_chat_response(
            resp_json,
            "qwen3.5-0.8b-weight-space-programming",
            Some("req_local".into()),
            45,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(parsed.meta.resolved_protocol, "lmstudio_native");
    assert_eq!(
        parsed.meta.resolved_model,
        "qwen3.5-0.8b-weight-space-programming"
    );
    assert_eq!(
        parsed.meta.provider_response_id.as_deref(),
        Some("resp_582058322d85a2b08528e156190ad1e0285ab52265f9e616")
    );
    assert_eq!(parsed.meta.ttft_ms, Some(20));
    assert_eq!(parsed.usage.input_tokens, 30);
    assert_eq!(parsed.usage.output_tokens, 37);
    assert_eq!(parsed.usage.reasoning_tokens, Some(12));
    assert_eq!(
        parsed.reasoning_text().as_deref(),
        Some("Thinking about color rhymes.")
    );
    assert_eq!(parsed.text(), "Blue is true, and bright as morning dew!");

    // 3. Streaming SSE decoder + StreamAccumulator
    let sse = concat!(
        "event: chat.start\n",
        "data: {\"type\":\"chat.start\",\"model_instance_id\":\"qwen3.5-0.8b-weight-space-programming\"}\n\n",
        "event: prompt_processing.start\n",
        "data: {\"type\":\"prompt_processing.start\"}\n\n",
        "event: prompt_processing.progress\n",
        "data: {\"type\":\"prompt_processing.progress\",\"progress\":1}\n\n",
        "event: reasoning.start\n",
        "data: {\"type\":\"reasoning.start\"}\n\n",
        "event: reasoning.delta\n",
        "data: {\"type\":\"reasoning.delta\",\"content\":\"Step 1\"}\n\n",
        "event: reasoning.end\n",
        "data: {\"type\":\"reasoning.end\"}\n\n",
        "event: message.start\n",
        "data: {\"type\":\"message.start\"}\n\n",
        "event: message.delta\n",
        "data: {\"type\":\"message.delta\",\"content\":\"Sky\"}\n\n",
        "event: message.delta\n",
        "data: {\"type\":\"message.delta\",\"content\":\" high!\"}\n\n",
        "event: message.end\n",
        "data: {\"type\":\"message.end\"}\n\n",
        "event: chat.end\n",
        "data: {\"type\":\"chat.end\",\"result\":{\"model_instance_id\":\"qwen3.5-0.8b-weight-space-programming\",\"output\":[{\"type\":\"message\",\"content\":\"Sky high!\"}],\"stats\":{\"input_tokens\":11,\"total_output_tokens\":9,\"reasoning_output_tokens\":2,\"time_to_first_token_seconds\":0.025},\"response_id\":\"resp_stream_99\"}}\n\n",
    );
    let mut decoder = LmStudioStreamDecoder::new(
        "lmstudio".into(),
        "qwen3.5-0.8b-weight-space-programming".into(),
        None,
        Vec::new(),
    );
    let mut acc = StreamAccumulator::new();
    for ev in decoder
        .push_bytes(sse.as_bytes())
        .into_iter()
        .chain(decoder.finish())
    {
        acc.push(&ev.unwrap());
    }
    let final_resp = acc.finish();
    assert_eq!(final_resp.text(), "Sky high!");
    assert_eq!(final_resp.reasoning_text().as_deref(), Some("Step 1"));
    assert_eq!(final_resp.meta.resolved_protocol, "lmstudio_native");
    assert_eq!(
        final_resp.meta.provider_response_id.as_deref(),
        Some("resp_stream_99")
    );
    assert_eq!(final_resp.usage.input_tokens, 11);
    assert_eq!(final_resp.usage.output_tokens, 9);
    assert_eq!(final_resp.usage.reasoning_tokens, Some(2));
}

#[test]
fn mcp_servers_request_response_and_stream_conformance() {
    let hf_mcp = McpServerConfig::new("huggingface", "https://huggingface.co/mcp")
        .with_allowed_tools(["model_search"])
        .with_authorization_token("hf_test_secret");
    let custom_mcp = McpServerConfig::new("internal-kb", "https://mcp.internal.example/sse")
        .with_header("Authorization", "Token custom_xyz")
        .with_require_approval("never");

    // 1. LM Studio native /api/v1/chat -> `integrations` + `tool_call` parsing + SSE
    let lms = LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let lms_req = ChatRequest::new(
        "qwen3.5-0.8b-weight-space-programming",
        vec![Message::user(
            "What is the top trending model on hugging face?",
        )],
    )
    .with_mcp_server(hf_mcp.clone());
    let lms_ctx = CallContext::pinned("lmstudio", "qwen3.5-0.8b-weight-space-programming");
    let (lms_body, lms_warn) = lms
        .build_chat_request_body(&lms_ctx, &lms_req, false)
        .unwrap();
    assert!(lms_warn.is_empty());
    assert_eq!(lms_body["integrations"].as_array().unwrap().len(), 1);
    assert_eq!(lms_body["integrations"][0]["type"], "ephemeral_mcp");
    assert_eq!(lms_body["integrations"][0]["server_label"], "huggingface");
    assert_eq!(
        lms_body["integrations"][0]["server_url"],
        "https://huggingface.co/mcp"
    );
    assert_eq!(
        lms_body["integrations"][0]["allowed_tools"],
        json!(["model_search"])
    );
    assert_eq!(
        lms_body["integrations"][0]["headers"]["Authorization"],
        "Bearer hf_test_secret"
    );

    let lms_resp_json = br#"{
        "model_instance_id": "qwen3.5-0.8b-weight-space-programming",
        "output": [
            {
                "type": "tool_call",
                "tool": "model_search",
                "arguments": {"sort": "trendingScore", "limit": 1},
                "output": "[{\"id\":\"meta-llama/Llama-4\"}]",
                "provider_info": {"type": "ephemeral_mcp", "server_label": "huggingface"}
            },
            {
                "type": "message",
                "content": "The top trending model is meta-llama/Llama-4."
            }
        ],
        "stats": {"input_tokens": 20, "total_output_tokens": 18},
        "response_id": "resp_mcp_1"
    }"#;
    let parsed_lms = lms
        .parse_chat_response(lms_resp_json, "qwen3.5", None, 10, Vec::new())
        .unwrap();
    assert_eq!(parsed_lms.tool_uses().len(), 1);
    assert_eq!(parsed_lms.tool_uses()[0].1, "model_search");
    assert!(matches!(
        &parsed_lms.message.content[0],
        ContentBlock::ToolUse {
            provider_item_id: Some(pid),
            ..
        } if pid == "mcp:huggingface"
    ));
    assert!(matches!(
        &parsed_lms.message.content[1],
        ContentBlock::ToolResult {
            is_error: false,
            content,
            ..
        } if matches!(content.first(), Some(ToolResultContent::Text { text }) if text.contains("Llama-4"))
    ));
    assert_eq!(
        parsed_lms.text(),
        "The top trending model is meta-llama/Llama-4."
    );

    let lms_mcp_sse = concat!(
        "event: chat.start\n",
        "data: {\"type\":\"chat.start\",\"model_instance_id\":\"qwen3.5\"}\n\n",
        "event: tool_call.start\n",
        "data: {\"type\":\"tool_call.start\",\"tool\":\"model_search\",\"provider_info\":{\"type\":\"ephemeral_mcp\",\"server_label\":\"huggingface\"}}\n\n",
        "event: tool_call.arguments\n",
        "data: {\"type\":\"tool_call.arguments\",\"arguments\":{\"limit\":1}}\n\n",
        "event: tool_call.success\n",
        "data: {\"type\":\"tool_call.success\"}\n\n",
        "event: message.delta\n",
        "data: {\"type\":\"message.delta\",\"content\":\"Done.\"}\n\n",
        "event: chat.end\n",
        "data: {\"type\":\"chat.end\",\"result\":{\"model_instance_id\":\"qwen3.5\",\"stats\":{\"input_tokens\":10,\"total_output_tokens\":5},\"response_id\":\"resp_mcp_stream\"}}\n\n",
    );
    let mut dec = LmStudioStreamDecoder::new("lmstudio".into(), "qwen3.5".into(), None, Vec::new());
    let mut acc = StreamAccumulator::new();
    for ev in dec
        .push_bytes(lms_mcp_sse.as_bytes())
        .into_iter()
        .chain(dec.finish())
    {
        acc.push(&ev.unwrap());
    }
    let streamed = acc.finish();
    assert_eq!(streamed.tool_uses().len(), 1);
    assert_eq!(streamed.tool_uses()[0].1, "model_search");
    assert_eq!(streamed.tool_uses()[0].2["limit"], 1);
    assert_eq!(streamed.text(), "Done.");

    // 2. OpenAI Responses -> `tools` merges function tools, `mcp_servers`, and `extra_params["tools"]`
    let oai = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );
    let mut oai_req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("Weather + models?")])
        .with_tools(vec![{
            let mut tool = ToolDefinition::new("get_current_weather", json!({"type": "object"}));
            tool.strict = true;
            tool
        }])
        .with_tool_choice(ToolChoice::Auto)
        .with_mcp_server(custom_mcp.clone());
    oai_req
        .extra_params
        .insert("tools".into(), json!([{"type": "web_search"}]));
    let oai_ctx = CallContext::pinned("openai", "gpt-5.4-mini");
    let (oai_body, _) = oai.build_request_body(&oai_ctx, &oai_req, false).unwrap();
    let oai_tools = oai_body["tools"].as_array().unwrap();
    assert_eq!(oai_tools.len(), 3);
    assert_eq!(oai_tools[0]["type"], "function");
    assert_eq!(oai_tools[1]["type"], "mcp");
    assert_eq!(oai_tools[1]["server_label"], "internal-kb");
    assert_eq!(oai_tools[1]["headers"]["Authorization"], "Token custom_xyz");
    assert_eq!(oai_tools[1]["require_approval"], "never");
    assert_eq!(oai_tools[2]["type"], "web_search");

    let oai_resp_json = br#"{
        "id": "resp_oai_mcp",
        "model": "gpt-5.4-mini",
        "status": "completed",
        "output": [
            {
                "id": "mcp_1",
                "type": "mcp_call",
                "server_label": "internal-kb",
                "name": "search_docs",
                "arguments": "{\"q\":\"rust\"}",
                "output": "Found 2 docs"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Here are the docs."}]
            }
        ],
        "usage": {"input_tokens": 50, "output_tokens": 12}
    }"#;
    let parsed_oai = oai
        .parse_response(oai_resp_json, None, 15, Vec::new())
        .unwrap();
    assert_eq!(parsed_oai.finish_reason, FinishReason::Stop);
    // OpenAI ran the MCP call itself: it is kept verbatim for replay, not handed to the
    // application as a call to execute.
    assert!(parsed_oai.tool_uses().is_empty());
    assert!(matches!(
        &parsed_oai.message.content[0],
        ContentBlock::Opaque { provider, item }
            if provider == "open_responses" && item["type"] == "mcp_call" && item["name"] == "search_docs"
    ));
    assert_eq!(parsed_oai.text(), "Here are the docs.");

    // 3. Anthropic Messages -> `mcp_servers` + auto `mcp-client-2025-11-20` beta + `mcp_tool_use`/`mcp_tool_result`
    let ant = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        dummy_signer("api.anthropic.com"),
    );
    let ant_req = ChatRequest::new("claude-sonnet-4-6", vec![Message::user("Search HF")])
        .with_mcp_server(hf_mcp.clone());
    let ant_ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let headers = ant.request_headers(&ant_req);
    assert!(
        headers
            .iter()
            .any(|(k, v)| k == "anthropic-beta" && v.contains("mcp-client-2025-11-20"))
    );
    let (ant_body, _, _) = ant.build_request_body(&ant_ctx, &ant_req, false).unwrap();
    assert_eq!(ant_body["mcp_servers"][0]["type"], "url");
    assert_eq!(ant_body["mcp_servers"][0]["name"], "huggingface");
    assert_eq!(
        ant_body["mcp_servers"][0]["authorization_token"],
        "hf_test_secret"
    );
    assert!(
        ant_body["mcp_servers"][0]
            .get("tool_configuration")
            .is_none()
    );
    assert_eq!(
        ant_body["tools"][0],
        json!({
            "type": "mcp_toolset",
            "mcp_server_name": "huggingface",
            "default_config": {"enabled": false},
            "configs": {"model_search": {"enabled": true}}
        })
    );

    let ant_resp_json = br#"{
        "id": "msg_mcp_1",
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "content": [
            {
                "type": "mcp_tool_use",
                "id": "mcptoolu_1",
                "name": "model_search",
                "server_name": "huggingface",
                "input": {"limit": 1}
            },
            {
                "type": "mcp_tool_result",
                "tool_use_id": "mcptoolu_1",
                "is_error": false,
                "content": [{"type": "text", "text": "Qwen3.5"}]
            },
            {
                "type": "text",
                "text": "Top result: Qwen3.5."
            }
        ],
        "usage": {"input_tokens": 40, "output_tokens": 10}
    }"#;
    let parsed_ant = ant
        .parse_response(ant_resp_json, None, 20, None, Vec::new())
        .unwrap();
    // MCP calls run on Anthropic's side: kept verbatim for replay, never client tool calls.
    assert!(parsed_ant.tool_uses().is_empty());
    let opaque: Vec<&str> = parsed_ant
        .message
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Opaque { provider, item } if provider == "anthropic" => {
                item["type"].as_str()
            }
            _ => None,
        })
        .collect();
    assert_eq!(opaque, ["mcp_tool_use", "mcp_tool_result"]);
    assert_eq!(parsed_ant.text(), "Top result: Qwen3.5.");

    // 4. Preflight guards on OpenAI Chat, Gemini, and Bedrock
    let oa_chat = OpenAiChatAdapter::new(
        "oa-chat",
        "https://api.openai.com/v1",
        dummy_transport(),
        dummy_signer("api.openai.com"),
    );
    let gem = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        dummy_signer("generativelanguage.googleapis.com"),
    );
    let bed = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        dummy_signer("bedrock-runtime.us-east-1.amazonaws.com"),
    );
    let mcp_req = ChatRequest::new("m", vec![Message::user("hi")]).with_mcp_server(hf_mcp);
    let strict_ctx = CallContext::pinned("ep", "m");
    let warn_ctx = strict_ctx
        .clone()
        .with_degradation(DegradationPolicy::WarnAndDrop);

    assert!(
        oa_chat
            .build_request_body(&strict_ctx, &mcp_req, false)
            .is_err()
    );
    let (_, w1) = oa_chat
        .build_request_body(&warn_ctx, &mcp_req, false)
        .unwrap();
    assert!(w1.iter().any(|w| w.contains("mcp_servers")));

    assert!(gem.build_request_body(&strict_ctx, &mcp_req).is_err());
    let (_, w2) = gem.build_request_body(&warn_ctx, &mcp_req).unwrap();
    assert!(w2.iter().any(|w| w.contains("mcp_servers")));

    assert!(bed.build_converse_body(&strict_ctx, &mcp_req).is_err());
    let (_, _, w3) = bed.build_converse_body(&warn_ctx, &mcp_req).unwrap();
    assert!(w3.iter().any(|w| w.contains("mcp_servers")));
}

#[test]
fn audit_reserved_chat_model_survives_encoding() {
    let adapter = OpenAiChatAdapter::new(
        "ep",
        "https://example.com/v1",
        dummy_transport(),
        dummy_signer("example.com"),
    );
    let ctx = CallContext::pinned("ep", "gpt-5.4-mini");
    let mut req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("hi")]);
    req.extra_params.insert("model".into(), json!("gpt-5.4"));
    if let Ok((body, _)) = adapter.build_request_body(&ctx, &req, false) {
        assert_eq!(body["model"], req.model);
    }
}
