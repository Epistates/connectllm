//! OpenAI Responses and Chat Completions wire mappings: request fields, hosted tools, cache
//! controls, usage, finish reasons and the Azure OpenAI v1 surface.

use super::common::{MockResp, spawn_mock_server};
use crate::Client;
use crate::auth::BearerAuthSigner;
use crate::protocols::OpenResponsesAdapter;
use crate::protocols::open_responses::OpenResponsesStreamDecoder;
use crate::protocols::openai_chat::OpenAiChatStreamDecoder;
use crate::protocols::{self, OpenAiChatAdapter};
use crate::transport::{HttpTransport, TransportConfig};
use crate::{Provider, protocols::MaxTokensField};
use connectllm_core::ReasoningBlock;
use connectllm_core::{
    BuiltinTool, CacheControl, CallContext, ChatRequest, ChatResponse, ContentBlock,
    DegradationPolicy, FinishReason, LlmError, MediaKind, MediaSource, Message, ReasoningConfig,
    ReasoningEffort, ResponseFormat, Role, StreamAccumulator, StreamEvent, ToolDefinition,
    ToolResultContent, TrustedHostPolicy, Verbosity, WireProtocol,
};
use serde_json::{Value, json};
use std::sync::Arc;

fn transport() -> HttpTransport {
    HttpTransport::new(TransportConfig::default()).unwrap()
}

fn signer(host: &str) -> Arc<dyn connectllm_core::AuthSigner> {
    Arc::new(BearerAuthSigner::new(
        "test-token",
        TrustedHostPolicy::https_hosts([host]),
    ))
}

fn responses() -> OpenResponsesAdapter {
    OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        transport(),
        signer("api.openai.com"),
    )
}

fn chat() -> OpenAiChatAdapter {
    OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        transport(),
        signer("api.openai.com"),
    )
}

fn ctx(policy: DegradationPolicy, model: &str) -> CallContext {
    let mut ctx = CallContext::pinned("openai", model);
    ctx.degradation = policy;
    ctx
}

fn strict(model: &str) -> CallContext {
    ctx(DegradationPolicy::Strict, model)
}

fn lenient(model: &str) -> CallContext {
    ctx(DegradationPolicy::WarnAndDrop, model)
}

fn sse(frames: &[Value]) -> String {
    frames.iter().map(|f| format!("data: {f}\n\n")).collect()
}

fn accumulate(events: Vec<Result<StreamEvent, LlmError>>) -> (ChatResponse, Vec<StreamEvent>) {
    let mut acc = StreamAccumulator::new();
    let mut seen = Vec::new();
    for ev in events {
        let ev = ev.unwrap();
        acc.push(&ev);
        seen.push(ev);
    }
    (acc.finish(), seen)
}

fn user_with_cache(text: &str, cache: CacheControl) -> Message {
    Message::new(Role::User, vec![ContentBlock::text_cached(text, cache)])
}

// ---- extra_params ----

#[test]
fn extra_params_deep_merge_objects_instead_of_replacing_them() {
    let mut req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")])
        .with_response_format(ResponseFormat::JsonObject)
        .with_tools(vec![ToolDefinition::new("f", json!({"type": "object"}))]);
    req.extra_params
        .insert("text".into(), json!({"verbosity": "low"}));
    req.extra_params
        .insert("reasoning".into(), json!({"mode": "pro"}));
    req.extra_params
        .insert("tools".into(), json!([{"type": "image_generation"}]));
    req.reasoning = Some({
        let mut r = ReasoningConfig::default();
        r.effort = Some(ReasoningEffort::High);
        r
    });
    let (body, _) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert_eq!(body["text"]["format"]["type"], "json_object");
    assert_eq!(body["text"]["verbosity"], "low");
    assert_eq!(body["reasoning"]["effort"], "high");
    assert_eq!(body["reasoning"]["mode"], "pro");
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[1]["type"], "image_generation");

    let mut req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")]);
    req.extra_params.insert(
        "stream_options".into(),
        json!({"include_obfuscation": false}),
    );
    req.extra_params.insert("top_p".into(), json!(0.5));
    let (body, _) = chat()
        .build_request_body(&strict("gpt-6.2-sol"), &req, true)
        .unwrap();
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["stream_options"]["include_obfuscation"], false);
    assert_eq!(body["top_p"], 0.5);

    // Reserved keys are still refused.
    let mut req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")]);
    req.extra_params.insert("model".into(), json!("other"));
    assert!(
        responses()
            .build_request_body(&strict("gpt-6.2-sol"), &req, false)
            .is_err()
    );
}

// ---- request fields ----

#[test]
fn verbosity_store_parallel_calls_safety_identifier_and_minimal_effort_map_to_both_apis() {
    let req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")])
        .with_response_format(ResponseFormat::JsonObject)
        .with_verbosity(Verbosity::Low)
        .with_store(false)
        .with_parallel_tool_calls(false)
        .with_safety_identifier("user-hash")
        .with_service_tier("flex")
        .with_reasoning({
            let mut r = ReasoningConfig::default();
            r.effort = Some(ReasoningEffort::Minimal);
            r
        });
    let (body, warnings) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(body["text"]["verbosity"], "low");
    assert_eq!(body["text"]["format"]["type"], "json_object");
    assert_eq!(body["store"], false);
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["safety_identifier"], "user-hash");
    assert_eq!(body["service_tier"], "flex");
    assert_eq!(body["reasoning"]["effort"], "minimal");
    assert!(body.get("user").is_none());

    let (body, _) = chat()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert_eq!(body["verbosity"], "low");
    assert_eq!(body["store"], false);
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["safety_identifier"], "user-hash");
    assert_eq!(body["reasoning_effort"], "minimal");
}

#[test]
fn prompt_cache_retention_maps_to_the_nearest_supported_ttl() {
    let body_for = |model: &str, retention: &str, use_chat: bool| {
        let req = ChatRequest::new(model, vec![Message::user("Q")])
            .with_prompt_cache_retention(retention);
        if use_chat {
            chat().build_request_body(&lenient(model), &req, false)
        } else {
            responses().build_request_body(&lenient(model), &req, false)
        }
        .unwrap()
    };

    for (retention, ttl, warns) in [
        ("5m", "30m", true),
        ("30m", "30m", false),
        ("1h", "12h", true),
        ("12h", "12h", false),
        ("24h", "12h", true),
    ] {
        let (body, warnings) = body_for("gpt-6.2-sol", retention, false);
        assert_eq!(body["prompt_cache_options"]["ttl"], ttl, "{retention}");
        assert!(body.get("prompt_cache_retention").is_none());
        assert_eq!(!warnings.is_empty(), warns, "{retention}: {warnings:?}");
    }
    // `in_memory` is the default caching: nothing to send.
    let (body, warnings) = body_for("gpt-6.2-sol", "in_memory", false);
    assert!(body.get("prompt_cache_options").is_none());
    assert!(body.get("prompt_cache_retention").is_none());
    assert!(warnings.is_empty());

    // Chat Completions takes only `30m`.
    let (body, warnings) = body_for("gpt-6.2-sol", "1h", true);
    assert_eq!(body["prompt_cache_options"]["ttl"], "30m");
    assert!(warnings.iter().any(|w| w.contains("`1h`")));

    // A deployment name or alias the adapter does not recognise gets the current API.
    let (body, _) = body_for("prod-chat-deployment", "30m", false);
    assert_eq!(body["prompt_cache_options"]["ttl"], "30m");

    // Models before GPT-5.6 keep the legacy field and its values.
    for model in [
        "gpt-5.4",
        "gpt-5.5-pro",
        "gpt-4.1-mini",
        "o3",
        "openai/gpt-5",
    ] {
        let (body, _) = body_for(model, "24h", false);
        assert_eq!(body["prompt_cache_retention"], "24h", "{model}");
        assert!(body.get("prompt_cache_options").is_none(), "{model}");
    }
    let (body, warnings) = body_for("gpt-5.4", "5m", true);
    assert_eq!(body["prompt_cache_retention"], "in_memory");
    assert!(!warnings.is_empty());

    // A value that is not a duration fails under Strict and is dropped otherwise.
    let req =
        ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")]).with_prompt_cache_retention("x");
    let err = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    let (body, warnings) = responses()
        .build_request_body(&lenient("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(body.get("prompt_cache_options").is_none());
    assert_eq!(warnings.len(), 1);
}

#[test]
fn cache_breakpoints_map_to_prompt_cache_breakpoint_on_current_openai_models() {
    let req = ChatRequest::new(
        "gpt-6.2-sol",
        vec![
            Message::new(
                Role::System,
                vec![ContentBlock::text_cached(
                    "Long system prompt",
                    CacheControl::ephemeral_1h(),
                )],
            ),
            user_with_cache("Question", CacheControl::ephemeral_5m()),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id: "call_1".into(),
                    name: "f".into(),
                    input: json!({}),
                    provider_item_id: None,
                    extra: Default::default(),
                }],
            ),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "call_1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Text {
                        text: "result".into(),
                    }],
                    cache_control: Some(CacheControl::default()),
                }],
            ),
        ],
    );
    let (body, _) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    // The system turn moves into `input`, where a part can carry the breakpoint.
    assert!(body.get("instructions").is_none());
    let input = body["input"].as_array().unwrap();
    assert_eq!(input[0]["role"], "system");
    assert_eq!(
        input[0]["content"][0]["prompt_cache_breakpoint"],
        json!({"mode": "explicit", "ttl": "12h"})
    );
    assert_eq!(
        input[1]["content"][0]["prompt_cache_breakpoint"],
        json!({"mode": "explicit", "ttl": "30m"})
    );
    assert_eq!(input[3]["type"], "function_call_output");
    assert_eq!(
        input[3]["output"],
        json!([{"type": "input_text", "text": "result",
                "prompt_cache_breakpoint": {"mode": "explicit"}}])
    );

    let (body, _) = chat()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(
        messages[0]["content"][0]["prompt_cache_breakpoint"]["ttl"],
        "12h"
    );
    assert_eq!(messages[1]["content"][0]["text"], "Question");
    assert_eq!(messages[3]["role"], "tool");
    assert_eq!(
        messages[3]["content"][0]["prompt_cache_breakpoint"]["mode"],
        "explicit"
    );

    // Older models, and servers other than OpenAI, get no breakpoints.
    let mut old = req.clone();
    old.model = "gpt-5.4".into();
    let (body, _) = responses()
        .build_request_body(&strict("gpt-5.4"), &old, false)
        .unwrap();
    assert_eq!(body["instructions"], "Long system prompt");
    assert!(!body.to_string().contains("prompt_cache_breakpoint"));
    let xai = OpenResponsesAdapter::new(
        "xai",
        "https://api.x.ai/v1",
        transport(),
        signer("api.x.ai"),
    );
    let (body, _) = xai
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(!body.to_string().contains("prompt_cache_breakpoint"));
    let groq = OpenAiChatAdapter::new(
        "groq",
        "https://api.groq.com/openai/v1",
        transport(),
        signer("api.groq.com"),
    );
    let (body, _) = groq
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(!body.to_string().contains("prompt_cache_breakpoint"));
    assert_eq!(body["messages"][1]["content"], "Question");
}

// ---- media ----

#[test]
fn responses_media_parts_use_the_responses_shapes() {
    let media = |kind, source| ContentBlock::Media {
        extra: Default::default(),
        kind,
        source,
        detail: None,
        cache_control: None,
    };
    let req = ChatRequest::new(
        "gpt-6.2-sol",
        vec![Message::new(
            Role::User,
            vec![
                media(
                    MediaKind::Audio,
                    MediaSource::Bytes {
                        mime_type: "audio/wav".into(),
                        data: bytes::Bytes::from_static(b"RIFF"),
                    },
                ),
                media(
                    MediaKind::Audio,
                    MediaSource::ProviderFileRef {
                        provider: "openai".into(),
                        file_id: "file_audio".into(),
                        mime_type: None,
                    },
                ),
                media(
                    MediaKind::Image,
                    MediaSource::ProviderFileRef {
                        provider: "openai".into(),
                        file_id: "file_img".into(),
                        mime_type: None,
                    },
                ),
                media(
                    MediaKind::Document,
                    MediaSource::Bytes {
                        mime_type: "application/pdf".into(),
                        data: bytes::Bytes::from_static(b"%PDF"),
                    },
                ),
            ],
        )],
    );
    let (body, warnings) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(warnings.is_empty());
    let parts = body["input"][0]["content"].as_array().unwrap();
    assert_eq!(
        parts[0],
        json!({"type": "input_audio", "audio_url": "data:audio/wav;base64,UklGRg=="})
    );
    assert_eq!(
        parts[1],
        json!({"type": "input_audio", "file_id": "file_audio"})
    );
    assert_eq!(
        parts[2],
        json!({"type": "input_image", "file_id": "file_img"})
    );
    assert_eq!(parts[3]["type"], "input_file");
    assert_eq!(parts[3]["filename"], "document.pdf");

    let remote_audio = ChatRequest::new(
        "gpt-6.2-sol",
        vec![Message::new(
            Role::User,
            vec![media(
                MediaKind::Audio,
                MediaSource::Url {
                    url: "https://example.com/a.mp3".into(),
                    mime_type: None,
                },
            )],
        )],
    );
    assert!(
        responses()
            .build_request_body(&strict("gpt-6.2-sol"), &remote_audio, false)
            .is_err()
    );
    let (_, warnings) = responses()
        .build_request_body(&lenient("gpt-6.2-sol"), &remote_audio, false)
        .unwrap();
    assert_eq!(warnings.len(), 1);
}

// ---- built-in tools ----

#[test]
fn builtin_tools_map_to_responses_hosted_tools() {
    let req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")]).with_builtin_tools(vec![
        BuiltinTool::WebSearch {
            max_uses: None,
            allowed_domains: vec!["docs.rs".into()],
            blocked_domains: Vec::new(),
            user_location: Some(json!({"type": "approximate", "country": "US"})),
        },
        BuiltinTool::FileSearch {
            vector_store_ids: vec!["vs_1".into()],
            max_num_results: Some(5),
        },
        BuiltinTool::CodeExecution {},
        BuiltinTool::Provider {
            provider: "open_responses".into(),
            spec: json!({"type": "image_generation", "quality": "low"}),
        },
    ]);
    let (body, warnings) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(warnings.is_empty());
    assert_eq!(
        body["tools"],
        json!([
            {"type": "web_search", "filters": {"allowed_domains": ["docs.rs"]},
             "user_location": {"type": "approximate", "country": "US"}},
            {"type": "file_search", "vector_store_ids": ["vs_1"], "max_num_results": 5},
            {"type": "code_interpreter", "container": {"type": "auto"}},
            {"type": "image_generation", "quality": "low"},
        ])
    );

    for unsupported in [
        BuiltinTool::UrlContext {},
        BuiltinTool::Provider {
            provider: "anthropic".into(),
            spec: json!({"type": "web_fetch_20250910"}),
        },
        BuiltinTool::WebSearch {
            max_uses: Some(3),
            allowed_domains: Vec::new(),
            blocked_domains: Vec::new(),
            user_location: None,
        },
    ] {
        let req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")])
            .with_builtin_tool(unsupported.clone());
        let err = responses()
            .build_request_body(&strict("gpt-6.2-sol"), &req, false)
            .unwrap_err();
        assert!(
            matches!(err, LlmError::UnsupportedCapability { .. }),
            "{unsupported:?}: {err:?}"
        );
        let (_, warnings) = responses()
            .build_request_body(&lenient("gpt-6.2-sol"), &req, false)
            .unwrap();
        assert_eq!(warnings.len(), 1, "{unsupported:?}");
    }

    let req = ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")]).with_builtin_tool(
        BuiltinTool::FileSearch {
            vector_store_ids: Vec::new(),
            max_num_results: None,
        },
    );
    assert!(matches!(
        responses().build_request_body(&lenient("gpt-6.2-sol"), &req, false),
        Err(LlmError::InvalidRequest { .. })
    ));
}

/// The output of a call that searched the web, listed MCP tools and stopped for approval of an
/// MCP call.
fn approval_response() -> Value {
    json!({
        "id": "resp_1",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "service_tier": "priority",
        "output": [
            {"type": "web_search_call", "id": "ws_1", "status": "completed",
             "action": {"type": "search", "query": "rust"}},
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "kb",
             "tools": [{"name": "search", "input_schema": {}}]},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "Let me check.",
                          "annotations": [{"type": "url_citation", "start_index": 0,
                                           "end_index": 3, "url": "https://docs.rs",
                                           "title": "Docs"}]}]},
            {"type": "mcp_approval_request", "id": "mcpr_1", "server_label": "kb",
             "name": "search", "arguments": "{\"q\":\"rust\"}"}
        ],
        "usage": {
            "input_tokens": 1000, "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 500,
                                     "cache_write_tokens_details": {"ttl_30m_tokens": 300,
                                                                    "ttl_12h_tokens": 200}},
            "output_tokens_details": {"reasoning_tokens": 5}
        }
    })
}

#[test]
fn hosted_tool_and_mcp_items_become_opaque_blocks_and_approvals_finish_as_tool_calls() {
    let resp = responses()
        .parse_response(
            approval_response().to_string().as_bytes(),
            None,
            1,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert!(resp.tool_uses().is_empty());
    let opaque: Vec<&Value> = resp
        .message
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Opaque { provider, item } if provider == "open_responses" => Some(item),
            _ => None,
        })
        .collect();
    let kinds: Vec<&str> = opaque.iter().map(|i| i["type"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        ["web_search_call", "mcp_list_tools", "mcp_approval_request"]
    );
    assert_eq!(resp.text(), "Let me check.");

    let usage = &resp.usage;
    assert_eq!(usage.cached_input_tokens, Some(200));
    assert_eq!(usage.cache_write_tokens, Some(500));
    assert_eq!(usage.cache_write_30m_tokens, Some(300));
    assert_eq!(usage.cache_write_12h_tokens, Some(200));
    assert_eq!(usage.service_tier.as_deref(), Some("priority"));
    assert_eq!(usage.server_tool_calls.get("web_search"), Some(&1));

    // The application approves: the response goes back verbatim with its answer.
    let mut history = vec![Message::user("Search the KB"), resp.message.clone()];
    history.push(Message::new(
        Role::User,
        vec![ContentBlock::opaque(
            "open_responses",
            json!({"type": "mcp_approval_response", "approval_request_id": "mcpr_1",
                   "approve": true}),
        )],
    ));
    let next = ChatRequest::new("gpt-6.2-sol", history);
    let (body, warnings) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &next, false)
        .unwrap();
    assert!(warnings.is_empty());
    let input = body["input"].as_array().unwrap();
    let types: Vec<&str> = input.iter().map(|i| i["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        [
            "message",
            "web_search_call",
            "mcp_list_tools",
            "message",
            "mcp_approval_request",
            "mcp_approval_response"
        ]
    );
    let output = approval_response();
    assert_eq!(input[1], output["output"][0]);
    assert_eq!(input[4], output["output"][3]);
}

#[test]
fn stream_emits_opaque_blocks_citations_and_usage_for_hosted_tools() {
    let frames = [
        json!({"type": "response.created", "sequence_number": 0,
               "response": {"id": "resp_1", "model": "gpt-6.2-sol", "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "sequence_number": 1,
               "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"}}),
        json!({"type": "response.web_search_call.searching", "output_index": 0,
               "item_id": "ws_1", "sequence_number": 2}),
        json!({"type": "response.output_item.done", "output_index": 0, "sequence_number": 3,
               "item": {"type": "web_search_call", "id": "ws_1", "status": "completed",
                        "action": {"type": "search", "query": "rust"}}}),
        json!({"type": "response.output_item.added", "output_index": 1, "sequence_number": 4,
               "item": {"type": "mcp_call", "id": "mcp_1", "server_label": "kb",
                        "name": "lookup", "arguments": ""}}),
        json!({"type": "response.mcp_call_arguments.delta", "output_index": 1,
               "item_id": "mcp_1", "delta": "{}", "sequence_number": 5}),
        json!({"type": "response.mcp_call.completed", "output_index": 1, "item_id": "mcp_1",
               "sequence_number": 6}),
        json!({"type": "response.output_item.done", "output_index": 1, "sequence_number": 7,
               "item": {"type": "mcp_call", "id": "mcp_1", "server_label": "kb",
                        "name": "lookup", "arguments": "{}", "output": "42"}}),
        json!({"type": "response.output_item.added", "output_index": 2, "sequence_number": 8,
               "item": {"type": "message", "id": "msg_1", "role": "assistant",
                        "status": "in_progress", "content": []}}),
        json!({"type": "response.output_text.delta", "output_index": 2, "item_id": "msg_1",
               "content_index": 0, "delta": "Rust docs", "sequence_number": 9}),
        json!({"type": "response.output_text.annotation.added", "output_index": 2,
               "item_id": "msg_1", "content_index": 0, "annotation_index": 0,
               "sequence_number": 10,
               "annotation": {"type": "url_citation", "start_index": 0, "end_index": 4,
                              "url": "https://docs.rs", "title": "Docs"}}),
        json!({"type": "response.output_item.done", "output_index": 2, "sequence_number": 11,
               "item": {"type": "message", "id": "msg_1", "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Rust docs"}]}}),
        json!({"type": "response.output_item.done", "output_index": 3, "sequence_number": 12,
               "item": {"type": "mcp_approval_request", "id": "mcpr_1", "server_label": "kb",
                        "name": "delete", "arguments": "{}"}}),
        json!({"type": "response.completed", "sequence_number": 13,
               "response": {"id": "resp_1", "status": "completed", "service_tier": "default",
                            "usage": {"input_tokens": 10, "output_tokens": 5,
                                      "input_tokens_details": {"cached_tokens": 0,
                                                               "cache_write_tokens": 8}}}}),
    ];
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(sse(&frames).as_bytes());
    events.extend(dec.finish());
    let (resp, seen) = accumulate(events);

    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(resp.text(), "Rust docs");
    let kinds: Vec<&str> = resp
        .message
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Opaque { item, .. } => item["type"].as_str(),
            _ => None,
        })
        .collect();
    assert_eq!(
        kinds,
        ["web_search_call", "mcp_call", "mcp_approval_request"]
    );
    assert!(seen.iter().any(|e| matches!(
        e,
        StreamEvent::Citation { url: Some(url), span: Some((0, 4)), .. } if url == "https://docs.rs"
    )));
    assert_eq!(resp.usage.cache_write_tokens, Some(8));
    // Without a TTL split the writes count at the default 30 minutes.
    assert_eq!(resp.usage.cache_write_30m_tokens, Some(8));
    assert_eq!(resp.usage.service_tier.as_deref(), Some("default"));
    assert_eq!(resp.usage.server_tool_calls.get("web_search"), Some(&1));
}

#[test]
fn hosted_shell_with_its_output_does_not_ask_for_action() {
    let body = json!({
        "id": "resp_1", "status": "completed",
        "output": [
            {"type": "shell_call", "id": "sh_1", "call_id": "c1", "action": {}},
            {"type": "shell_call_output", "id": "sho_1", "call_id": "c1", "output": []},
            {"type": "message", "content": [{"type": "output_text", "text": "Done"}]}
        ]
    });
    let resp = responses()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Stop);

    let body = json!({
        "id": "resp_1", "status": "completed",
        "output": [{"type": "shell_call", "id": "sh_1", "call_id": "c1", "action": {}}]
    });
    let resp = responses()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
}

#[test]
fn incomplete_reasons_and_background_statuses_map_to_finish_reasons() {
    let parse = |status: &str, reason: Option<&str>| {
        let body = json!({
            "id": "resp_1", "status": status,
            "incomplete_details": reason.map(|r| json!({"reason": r})),
            "output": [{"type": "function_call", "call_id": "c1", "name": "f",
                        "arguments": "{\"a\":"}]
        });
        responses()
            .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
            .unwrap()
    };
    assert_eq!(
        parse("incomplete", Some("max_output_tokens")).finish_reason,
        FinishReason::Length
    );
    assert_eq!(
        parse("incomplete", Some("reasoning_deadline_exceeded")).finish_reason,
        FinishReason::Length
    );
    assert_eq!(
        parse("incomplete", Some("content_filter")).finish_reason,
        FinishReason::ContentFilter
    );
    assert_eq!(
        parse("incomplete", Some("max_messages")).finish_reason,
        FinishReason::PauseTurn
    );
    assert_eq!(
        parse("incomplete", Some("steered")).finish_reason,
        FinishReason::PauseTurn
    );
    assert_eq!(
        parse("completed", None).finish_reason,
        FinishReason::ToolCalls
    );

    let body = json!({"id": "resp_bg", "status": "queued", "output": []});
    let resp = responses()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Unknown);
    assert!(resp.meta.warnings.iter().any(|w| w.contains("resp_bg")));
}

// ---- Chat Completions ----

#[test]
fn chat_usage_reads_cache_writes_deepseek_hits_and_service_tier() {
    let body = json!({
        "id": "chatcmpl_1", "model": "gpt-6.2-sol", "service_tier": "flex",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2,
                  "prompt_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 60}}
    });
    let resp = chat()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.usage.cached_input_tokens, Some(10));
    assert_eq!(resp.usage.cache_write_tokens, Some(60));
    assert_eq!(resp.usage.cache_write_30m_tokens, Some(60));
    assert_eq!(resp.usage.service_tier.as_deref(), Some("flex"));

    // The public parser agrees.
    let usage = protocols::parse_usage(WireProtocol::OpenAiChat, &body).unwrap();
    assert_eq!(usage.cache_write_tokens, Some(60));
    assert_eq!(usage.service_tier.as_deref(), Some("flex"));
    let usage = protocols::parse_usage(
        WireProtocol::OpenResponses,
        &json!({"type": "response.completed",
            "response": approval_response()}),
    )
    .unwrap();
    assert_eq!(usage.cache_write_12h_tokens, Some(200));
    assert_eq!(usage.service_tier.as_deref(), Some("priority"));

    let deepseek = json!({
        "id": "x", "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2,
                  "prompt_cache_hit_tokens": 64, "prompt_cache_miss_tokens": 36}
    });
    let resp = chat()
        .parse_response(deepseek.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.usage.cached_input_tokens, Some(64));

    let frames = "data: {\"id\":\"c\",\"service_tier\":\"priority\",\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
        data: {\"id\":\"c\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
        data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cache_write_tokens\":2}}}\n\n\
        data: [DONE]\n\n";
    let mut dec =
        OpenAiChatStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(frames.as_bytes());
    events.extend(dec.finish());
    let (resp, _) = accumulate(events);
    assert_eq!(resp.usage.cache_write_tokens, Some(2));
    assert_eq!(resp.usage.service_tier.as_deref(), Some("priority"));
}

fn deepseek_history(with_tools: bool) -> ChatRequest {
    let mut reasoning = ReasoningBlock::text("I should look it up.");
    reasoning.signature = None;
    let mut req = ChatRequest::new(
        "deepseek-flash",
        vec![
            Message::user("Weather?"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning(reasoning),
                    ContentBlock::ToolUse {
                        id: "call_1".into(),
                        name: "weather".into(),
                        input: json!({}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                ],
            ),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "call_1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Text {
                        text: "Sunny".into(),
                    }],
                    cache_control: None,
                }],
            ),
            Message::new(Role::Assistant, vec![ContentBlock::text("Sunny today.")]),
            Message::user("Tomorrow?"),
        ],
    );
    if with_tools {
        req = req.with_tools(vec![ToolDefinition::new(
            "weather",
            json!({"type": "object"}),
        )]);
    }
    req
}

#[test]
fn deepseek_replays_reasoning_content_round_trip() {
    let deepseek = OpenAiChatAdapter::new(
        "deepseek",
        "https://api.deepseek.com/v1",
        transport(),
        signer("api.deepseek.com"),
    )
    .with_max_tokens_field(MaxTokensField::MaxTokens);
    let (body, _) = deepseek
        .build_request_body(&strict("deepseek-flash"), &deepseek_history(true), false)
        .unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[1]["reasoning_content"], "I should look it up.");
    assert_eq!(messages[1]["tool_calls"][0]["id"], "call_1");
    // With tools in play every assistant turn carries the field, empty when it had none.
    assert_eq!(messages[3]["reasoning_content"], "");

    // Without tools only turns that reasoned carry it.
    let (body, _) = deepseek
        .build_request_body(&strict("deepseek-flash"), &deepseek_history(false), false)
        .unwrap();
    assert_eq!(
        body["messages"][1]["reasoning_content"],
        "I should look it up."
    );
    assert!(body["messages"][3].get("reasoning_content").is_none());

    // Other servers never get it.
    let (body, _) = chat()
        .build_request_body(&strict("gpt-6.2-sol"), &deepseek_history(true), false)
        .unwrap();
    assert!(!body.to_string().contains("reasoning_content"));

    // The response's `reasoning_content` comes back as a reasoning block, which replays.
    let reply = json!({
        "id": "x", "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": "tool_calls",
                     "message": {"role": "assistant", "content": null,
                                 "reasoning_content": "Check again.",
                                 "tool_calls": [{"id": "call_2", "type": "function",
                                                 "function": {"name": "weather",
                                                              "arguments": "{}"}}]}}]
    });
    let resp = deepseek
        .parse_response(reply.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    let mut next = deepseek_history(true);
    next.messages.push(resp.message);
    let (body, _) = deepseek
        .build_request_body(&strict("deepseek-flash"), &next, false)
        .unwrap();
    assert_eq!(body["messages"][5]["reasoning_content"], "Check again.");
}

// ---- presets and Azure ----

#[test]
fn xai_preset_speaks_responses() {
    let client = Client::builder()
        .with_provider("xai", Provider::XAI, "xk")
        .unwrap()
        .build();
    assert_eq!(
        client.endpoints()["xai"].protocol,
        WireProtocol::OpenResponses
    );
}

#[tokio::test]
async fn azure_v1_sends_deployment_as_model_without_api_version() {
    let (url, captured) = spawn_mock_server(|req| {
        if req.target.ends_with("/chat/completions") {
            MockResp::json(
                200,
                json!({"id": "c", "model": "dep", "choices": [{"index": 0,
                    "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}),
            )
        } else {
            MockResp::json(
                200,
                json!({"id": "r", "model": "dep", "status": "completed", "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}),
            )
        }
    });
    let client = Client::builder()
        .with_azure_openai_v1_api_key("az", format!("{url}/"), Some("my-dep".into()), "az-key")
        .unwrap()
        .with_azure_openai_v1_chat(
            "az-chat",
            format!("{url}/openai/v1"),
            None,
            Arc::new(
                crate::auth::HeaderAuthSigner::new(
                    "api-key",
                    "az-key",
                    TrustedHostPolicy::localhost_only(),
                )
                .unwrap(),
            ),
        )
        .unwrap()
        .build();
    let resp = client
        .chat(
            &CallContext::pinned("az", "gpt-6.2-sol"),
            ChatRequest::new("gpt-6.2-sol", vec![Message::user("Q")]),
        )
        .await
        .unwrap();
    assert_eq!(resp.text(), "ok");
    let resp = client
        .chat(
            &CallContext::pinned("az-chat", "mai-ds-r1"),
            ChatRequest::new("mai-ds-r1", vec![Message::user("Q")]),
        )
        .await
        .unwrap();
    assert_eq!(resp.text(), "ok");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs[0].target, "/openai/v1/responses");
    assert_eq!(
        reqs[0].headers.get("api-key").map(String::as_str),
        Some("az-key")
    );
    assert_eq!(reqs[0].json()["model"], "my-dep");
    assert_eq!(reqs[1].target, "/openai/v1/chat/completions");
    assert_eq!(reqs[1].json()["model"], "mai-ds-r1");
    assert!(reqs.iter().all(|r| !r.target.contains("api-version")));
}

#[test]
fn azure_hosts_get_openai_request_extensions() {
    let req = ChatRequest::new(
        "gpt-6.2-sol",
        vec![user_with_cache("Q", CacheControl::ephemeral_5m())],
    );
    for base in [
        "https://res.openai.azure.com/openai/v1",
        "https://res.services.ai.azure.com/openai/v1",
    ] {
        let host = url::Url::parse(base)
            .unwrap()
            .host_str()
            .unwrap()
            .to_string();
        let adapter = OpenResponsesAdapter::new("az", base, transport(), signer(&host));
        let (body, _) = adapter
            .build_request_body(&strict("gpt-6.2-sol"), &req, false)
            .unwrap();
        assert!(
            body.to_string().contains("prompt_cache_breakpoint"),
            "{base}"
        );
    }
    // A proxy in front of Azure is recognised through the v1 constructor.
    let adapter = OpenResponsesAdapter::azure_v1(
        "az",
        "https://llm-proxy.internal",
        transport(),
        signer("llm-proxy.internal"),
    )
    .with_deployment("dep");
    let (body, _) = adapter
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    assert!(body.to_string().contains("prompt_cache_breakpoint"));
    assert_eq!(body["model"], "dep");
}

/// Models that reject `none` or `minimal` effort get `low` with a warning, or an error under
/// `Strict`; models that accept them, and unknown deployment names, are sent unchanged.
#[test]
fn reasoning_effort_respects_models_that_reject_none_or_minimal() {
    let req = |model: &str, effort| {
        ChatRequest::new(model, vec![Message::user("Q")]).with_reasoning({
            let mut r = ReasoningConfig::default();
            r.effort = Some(effort);
            r
        })
    };
    for (model, effort, sent) in [
        ("gpt-6.2-sol", ReasoningEffort::None, "low"),
        ("gpt-6.2-astra-2026-11-01", ReasoningEffort::None, "low"),
        ("gpt-6.3-astra", ReasoningEffort::Minimal, "low"),
        ("gpt-6.1-sol", ReasoningEffort::Minimal, "low"),
        ("gpt-6.2-sol", ReasoningEffort::Minimal, "minimal"),
        ("gpt-5.4", ReasoningEffort::None, "none"),
        ("my-azure-deployment", ReasoningEffort::None, "none"),
        ("gpt-6.3-astra", ReasoningEffort::Max, "max"),
    ] {
        let r = req(model, effort);
        let (body, warnings) = responses()
            .build_request_body(&lenient(model), &r, false)
            .unwrap();
        assert_eq!(body["reasoning"]["effort"], sent, "{model} responses");
        assert_eq!(
            warnings.iter().any(|w| w.contains("reasoning effort")),
            sent != effort.as_str(),
            "{model}: {warnings:?}"
        );
        let (body, _) = chat()
            .build_request_body(&lenient(model), &r, false)
            .unwrap();
        assert_eq!(body["reasoning_effort"], sent, "{model} chat");
        if sent != effort.as_str() {
            for result in [
                responses()
                    .build_request_body(&strict(model), &r, false)
                    .map(|_| ()),
                chat()
                    .build_request_body(&strict(model), &r, false)
                    .map(|_| ()),
            ] {
                assert!(
                    matches!(result, Err(LlmError::UnsupportedCapability { .. })),
                    "{model}"
                );
            }
        }
    }
}

/// Answers every call with 100,000 input tokens and no geography in its usage.
struct HundredThousandTokens;

impl connectllm_core::ChatModel for HundredThousandTokens {
    fn capabilities(&self, _model: &str) -> Option<connectllm_core::ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> connectllm_core::BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async {
            let mut resp = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
            resp.usage.input_tokens = 100_000;
            resp.usage.mark_counts(true, true);
            Ok(resp)
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> connectllm_core::BoxFuture<
        'a,
        Result<connectllm_core::BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>,
    > {
        Box::pin(async move {
            let resp = self.chat(ctx, req).await?;
            let events = vec![
                Ok(StreamEvent::UsageUpdate {
                    usage: resp.usage.clone(),
                }),
                Ok(StreamEvent::MessageEnd {
                    finish_reason: FinishReason::Stop,
                    usage: resp.usage,
                    meta: resp.meta,
                }),
            ];
            Ok(Box::pin(futures_util::stream::iter(events))
                as connectllm_core::BoxStream<'static, _>)
        })
    }
}

#[tokio::test]
async fn openai_regional_processing_hosts_bill_their_region() {
    use crate::EndpointEntry;
    use crate::client::openai_residency_geo;
    use crate::interceptor::BudgetGuardInterceptor;
    use futures_util::StreamExt;

    for (url, geo) in [
        ("https://eu.api.openai.com/v1", Some("eu")),
        ("https://us.api.openai.com/v1/", Some("us")),
        ("https://jp.api.openai.com", Some("jp")),
        ("https://ae.api.openai.com/v1", Some("ae")),
        // Storage-only regions and other hosts carry no known uplift.
        ("https://gb.api.openai.com/v1", None),
        ("https://api.openai.com/v1", None),
        ("https://eu.api.openai.com.example.org/v1", None),
        ("not a url", None),
    ] {
        assert_eq!(openai_residency_geo(url).as_deref(), geo, "{url}");
    }
    let regional = Client::builder()
        .with_openai_responses(
            "eu",
            "https://eu.api.openai.com/v1",
            signer("eu.api.openai.com"),
        )
        .unwrap()
        .build();
    assert_eq!(
        regional.endpoints()["eu"].billing_geo.as_deref(),
        Some("eu")
    );

    let entry = |geo: Option<&str>| {
        EndpointEntry::new("ep", WireProtocol::OpenResponses)
            .with_chat(Arc::new(HundredThousandTokens))
            .with_billing_geo(geo.map(String::from))
    };
    let ctx = CallContext::pinned("ep", "gpt-5.4");
    let req =
        || ChatRequest::new("gpt-5.4", vec![Message::user("hi")]).with_max_output_tokens(1_000);

    // The usage reports the region, and the cost carries the 10% uplift.
    let client = Client::builder()
        .register_endpoint(entry(Some("eu")))
        .build();
    let resp = client.chat(&ctx, req()).await.unwrap();
    assert_eq!(resp.usage.inference_geo.as_deref(), Some("eu"));
    assert_eq!(resp.usage.cost_microdollars, Some(275_000));
    let mut stream = client.chat_stream(&ctx, req()).await.unwrap();
    let mut end = None;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::UsageUpdate { usage } => {
                assert_eq!(usage.inference_geo.as_deref(), Some("eu"));
            }
            StreamEvent::MessageEnd { usage, .. } => end = Some(usage),
            _ => {}
        }
    }
    assert_eq!(end.unwrap().cost_microdollars, Some(275_000));

    // The budget hold includes the uplift: 2 input and 1,000 output tokens reserve $0.015005
    // plain and $0.0165055 in a regional processing host.
    for (geo, fits) in [(None, true), (Some("eu"), false)] {
        let client = Client::builder()
            .register_endpoint(entry(geo))
            .with_interceptor(BudgetGuardInterceptor::new(Some(16_000)))
            .build();
        let result = client.chat(&ctx, req()).await;
        assert_eq!(result.is_ok(), fits, "{geo:?}: {:?}", result.as_ref().err());
    }
}

#[test]
fn stream_names_a_reasoning_item_before_its_summary() {
    let frames = [
        json!({"type": "response.created", "sequence_number": 0,
               "response": {"id": "resp_1", "model": "gpt-6.2-sol", "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "sequence_number": 1,
               "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
        json!({"type": "response.reasoning_summary_text.delta", "output_index": 0,
               "item_id": "rs_1", "summary_index": 0, "delta": "Plan.", "sequence_number": 2}),
        json!({"type": "response.output_item.done", "output_index": 0, "sequence_number": 3,
               "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc",
                        "summary": [{"type": "summary_text", "text": "Plan."}]}}),
        json!({"type": "response.completed", "sequence_number": 4,
               "response": {"id": "resp_1", "status": "completed",
                            "usage": {"input_tokens": 3, "output_tokens": 2}}}),
    ];
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(sse(&frames).as_bytes());
    events.extend(dec.finish());
    let (resp, seen) = accumulate(events);
    let start = seen
        .iter()
        .position(
            |e| matches!(e, StreamEvent::ReasoningStart { item_id: Some(id), .. } if id == "rs_1"),
        )
        .expect("a ReasoningStart naming rs_1");
    let delta = seen
        .iter()
        .position(|e| matches!(e, StreamEvent::ReasoningDelta { .. }))
        .unwrap();
    assert!(start < delta);
    let ContentBlock::Reasoning(rb) = &resp.message.content[0] else {
        panic!("reasoning first");
    };
    assert_eq!(rb.summary, ["Plan."]);
    let sig = rb.signature.as_ref().unwrap();
    assert_eq!(
        (sig.value.as_str(), sig.item_id.as_deref()),
        ("enc", Some("rs_1"))
    );
}

fn text_citations(resp: &ChatResponse) -> Vec<connectllm_core::Citation> {
    resp.message
        .content
        .iter()
        .flat_map(|b| match b {
            ContentBlock::Text { citations, .. } => citations.clone(),
            _ => Vec::new(),
        })
        .collect()
}

/// Responses `output_text` annotations become the text block's citations, unary and
/// streamed, whatever their type, and go back exactly as received. Other protocols' citations
/// are not sent.
#[test]
fn responses_annotations_are_kept_and_replayed() {
    let url = json!({"type": "url_citation", "start_index": 0, "end_index": 4,
                     "url": "https://docs.rs", "title": "Docs"});
    let file = json!({"type": "file_path", "file_id": "file_1", "index": 2});
    let body = json!({"id": "resp_c", "model": "gpt-6.2-sol", "status": "completed",
        "output": [{"type": "message", "id": "msg_c", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Rust docs.",
                                 "annotations": [url, file]}]}],
        "usage": {"input_tokens": 3, "output_tokens": 2}});
    let unary = responses()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();

    let delta = |d: &str| {
        json!({"type": "response.output_text.delta", "output_index": 0,
                                 "item_id": "msg_c", "content_index": 0, "delta": d})
    };
    let added = |i: u64, a: &Value| {
        json!({"type": "response.output_text.annotation.added",
        "output_index": 0, "item_id": "msg_c", "content_index": 0, "annotation_index": i,
        "annotation": a})
    };
    let frames = [
        json!({"type": "response.created", "response": {"id": "resp_c", "model": "gpt-6.2-sol"}}),
        delta("Rust "),
        delta("docs."),
        added(0, &url),
        added(1, &file),
        json!({"type": "response.completed", "response": {"id": "resp_c", "status": "completed",
               "usage": {"input_tokens": 3, "output_tokens": 2}}}),
    ];
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(sse(&frames).as_bytes());
    events.extend(dec.finish());
    let (streamed, _) = accumulate(events);

    for resp in [&unary, &streamed] {
        let cited = text_citations(resp);
        assert!(cited.iter().all(|c| c.protocol == "open_responses"));
        let wire: Vec<Value> = cited
            .iter()
            .map(connectllm_core::Citation::to_wire)
            .collect();
        assert_eq!(wire, [url.clone(), file.clone()]);

        let mut turn = resp.message.clone();
        if let ContentBlock::Text { citations, .. } = &mut turn.content[0] {
            citations.push(connectllm_core::Citation::new("anthropic", "char_location"));
        }
        let req = ChatRequest::new(
            "gpt-6.2-sol",
            vec![Message::user("Q"), turn, Message::user("Thanks")],
        );
        let (body, _) = responses()
            .build_request_body(&strict("gpt-6.2-sol"), &req, false)
            .unwrap();
        let message = body["input"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["role"] == "assistant")
            .unwrap()
            .clone();
        assert_eq!(message["content"][0]["annotations"], json!([url, file]));
    }
}

/// Chat Completions `message.annotations` and streamed `delta.annotations` become the text
/// block's citations. Chat takes no annotations on input, so none are sent back.
#[test]
fn chat_annotations_are_kept_but_not_sent_back() {
    let annotation = json!({"type": "url_citation", "url_citation": {
        "start_index": 0, "end_index": 4, "url": "https://docs.rs", "title": "Docs"}});
    let body = json!({"id": "c", "model": "gpt-6.2-sol", "choices": [{"index": 0,
        "finish_reason": "stop", "message": {"role": "assistant", "content": "Rust docs.",
        "annotations": [annotation]}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
    let unary = chat()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();

    let frames = [
        json!({"id": "c", "choices": [{"index": 0, "delta": {"content": "Rust docs."}}]}),
        json!({"id": "c", "choices": [{"index": 0, "delta": {"annotations": [annotation]}}]}),
        json!({"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ];
    let mut dec =
        OpenAiChatStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(format!("{}data: [DONE]\n\n", sse(&frames)).as_bytes());
    events.extend(dec.finish());
    let (streamed, seen) = accumulate(events);
    assert!(
        seen.iter()
            .any(|e| matches!(e, StreamEvent::Citation { url: Some(u), .. }
        if u == "https://docs.rs"))
    );

    for resp in [&unary, &streamed] {
        let cited = text_citations(resp);
        assert_eq!(cited.len(), 1);
        assert_eq!(cited[0].protocol, "openai_chat");
        assert_eq!(cited[0].to_wire(), annotation);
        let req = ChatRequest::new(
            "gpt-6.2-sol",
            vec![
                Message::user("Q"),
                resp.message.clone(),
                Message::user("Thanks"),
            ],
        );
        let (body, _) = chat()
            .build_request_body(&strict("gpt-6.2-sol"), &req, false)
            .unwrap();
        let assistant = &body["messages"][1];
        assert_eq!(assistant["role"], "assistant");
        assert!(assistant.get("annotations").is_none(), "{assistant}");
    }
}

/// Two message items as Codex gets them from GPT-5 and later: a commentary and a final answer.
fn phased_messages() -> [Value; 2] {
    [
        json!({"type": "message", "id": "msg_a", "status": "completed", "role": "assistant",
               "phase": "commentary",
               "content": [{"type": "output_text", "text": "Looking.", "annotations": []}]}),
        json!({"type": "message", "id": "msg_b", "status": "completed", "role": "assistant",
               "phase": "final_answer",
               "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}),
    ]
}

/// A message item's `id`, `status` and `phase` stay with its text, unary and streamed, and
/// each message goes back as its own input item with them.
#[test]
fn responses_message_items_keep_id_and_phase() {
    let [a, b] = phased_messages();
    let body = json!({"id": "resp_p", "model": "gpt-6.2-sol", "status": "completed",
        "output": [a, b], "usage": {"input_tokens": 3, "output_tokens": 2}});
    let unary = responses()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();

    let mut frames = vec![json!({"type": "response.created",
        "response": {"id": "resp_p", "model": "gpt-6.2-sol"}})];
    for (oi, item) in [&a, &b].into_iter().enumerate() {
        let mut opened = item.clone();
        opened["status"] = json!("in_progress");
        opened["content"] = json!([]);
        frames.push(
            json!({"type": "response.output_item.added", "output_index": oi,
                           "item": opened}),
        );
        frames.push(
            json!({"type": "response.output_text.delta", "output_index": oi,
                           "item_id": item["id"], "content_index": 0,
                           "delta": item["content"][0]["text"]}),
        );
        frames.push(
            json!({"type": "response.output_item.done", "output_index": oi,
                           "item": item}),
        );
    }
    frames.push(
        json!({"type": "response.completed", "response": {"id": "resp_p",
        "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2}}}),
    );
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(sse(&frames).as_bytes());
    events.extend(dec.finish());
    let (streamed, _) = accumulate(events);

    for resp in [&unary, &streamed] {
        let phases: Vec<Value> = resp
            .message
            .content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { provider_item, .. } => provider_item.get("phase").cloned(),
                _ => None,
            })
            .collect();
        assert_eq!(phases, [json!("commentary"), json!("final_answer")]);
        let req = ChatRequest::new(
            "gpt-6.2-sol",
            vec![
                Message::user("Q"),
                resp.message.clone(),
                Message::user("Go on"),
            ],
        );
        let (body, _) = responses()
            .build_request_body(&strict("gpt-6.2-sol"), &req, false)
            .unwrap();
        let sent: Vec<&Value> = body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["role"] == "assistant")
            .collect();
        let expected: Vec<Value> = [&a, &b]
            .iter()
            .map(|item| {
                let mut item = (*item).clone();
                // Empty annotations are not sent.
                item["content"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("annotations");
                item
            })
            .collect();
        assert_eq!(sent, expected.iter().collect::<Vec<_>>());
    }
}

/// The `reasoning` input item the adapter replays for `resp`'s reasoning block.
fn replayed_reasoning_item(resp: &ChatResponse) -> Value {
    let req = ChatRequest::new(
        "gpt-6.2-sol",
        vec![
            Message::user("Q"),
            resp.message.clone(),
            Message::user("Go on"),
        ],
    );
    let (body, _) = responses()
        .build_request_body(&strict("gpt-6.2-sol"), &req, false)
        .unwrap();
    body["input"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "reasoning")
        .cloned()
        .expect("a replayed reasoning item")
}

/// A reasoning item with several summary parts, as OpenAI returns it.
fn multi_part_reasoning_item() -> Value {
    json!({"type": "reasoning", "id": "rs_7", "encrypted_content": "enc_7",
           "summary": [{"type": "summary_text", "text": "**Plan**\n\nRead the file."},
                       {"type": "summary_text", "text": "**Check**\nRun the tests."},
                       {"type": "summary_text", "text": ""}]})
}

#[test]
fn reasoning_summary_parts_replay_as_the_same_parts() {
    let body = json!({"id": "resp_7", "model": "gpt-6.2-sol", "status": "completed",
        "output": [multi_part_reasoning_item(),
                   {"type": "message", "id": "msg_7", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done."}]}],
        "usage": {"input_tokens": 3, "output_tokens": 2}});
    let resp = responses()
        .parse_response(body.to_string().as_bytes(), None, 1, Vec::new())
        .unwrap();
    let ContentBlock::Reasoning(rb) = &resp.message.content[0] else {
        panic!("reasoning first");
    };
    assert_eq!(
        rb.summary,
        [
            "**Plan**\n\nRead the file.",
            "**Check**\nRun the tests.",
            ""
        ]
    );
    let item = replayed_reasoning_item(&resp);
    let original = multi_part_reasoning_item();
    assert_eq!(item["summary"], original["summary"]);
    assert_eq!(item["id"], "rs_7");
    assert_eq!(item["encrypted_content"], "enc_7");
}

#[test]
fn streamed_reasoning_summary_parts_stay_apart_and_replay_exactly() {
    let part = |event: &str, index: u64, extra: Value| {
        let mut frame = json!({"type": event, "output_index": 0, "item_id": "rs_7",
                               "summary_index": index});
        frame
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        frame
    };
    let added = |i| {
        part(
            "response.reasoning_summary_part.added",
            i,
            json!({"part": {"type": "summary_text", "text": ""}}),
        )
    };
    let delta = |i, d: &str| {
        part(
            "response.reasoning_summary_text.delta",
            i,
            json!({"delta": d}),
        )
    };
    let frames = [
        json!({"type": "response.created",
               "response": {"id": "resp_7", "model": "gpt-6.2-sol", "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0,
               "item": {"type": "reasoning", "id": "rs_7", "summary": []}}),
        added(0),
        delta(0, "**Plan**\n\nRead"),
        delta(0, " the file."),
        added(1),
        delta(1, "**Check**\n"),
        delta(1, "Run the tests."),
        // A part that opens and gets no text still comes back.
        added(2),
        json!({"type": "response.output_item.done", "output_index": 0,
               "item": multi_part_reasoning_item()}),
        json!({"type": "response.completed",
               "response": {"id": "resp_7", "status": "completed",
                            "usage": {"input_tokens": 3, "output_tokens": 2}}}),
    ];
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-6.2-sol".into(), None, Vec::new());
    let mut events = dec.push_bytes(sse(&frames).as_bytes());
    events.extend(dec.finish());
    let (resp, seen) = accumulate(events);
    let indices: Vec<usize> = seen
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningDelta { summary_index, .. } => Some(*summary_index),
            _ => None,
        })
        .collect();
    assert_eq!(indices, [0, 0, 0, 1, 1, 1, 2]);
    let ContentBlock::Reasoning(rb) = &resp.message.content[0] else {
        panic!("reasoning first");
    };
    assert_eq!(
        rb.summary,
        [
            "**Plan**\n\nRead the file.",
            "**Check**\nRun the tests.",
            ""
        ]
    );
    let item = replayed_reasoning_item(&resp);
    assert_eq!(item["summary"], multi_part_reasoning_item()["summary"]);
}

#[tokio::test]
async fn background_responses_on_a_regional_host_bill_its_region() {
    use crate::EndpointEntry;
    use crate::interceptor::BudgetGuardInterceptor;
    use connectllm_core::BackgroundState;

    let (url, _captured) = spawn_mock_server(|req| {
        let status = if req.method == "POST" {
            "queued"
        } else {
            "completed"
        };
        let mut body = json!({"id": "resp_bg", "object": "response", "model": "gpt-6.1-terra",
            "status": status, "background": true, "output": []});
        if status == "completed" {
            body["service_tier"] = json!("default");
            body["output"] = json!([{"type": "message", "id": "msg_1", "role": "assistant",
                "content": [{"type": "output_text", "text": "Done."}]}]);
            // 200K in and 100K out at $1 and $5 per million: $0.70 before the uplift.
            body["usage"] = json!({"input_tokens": 200_000, "output_tokens": 100_000});
        }
        MockResp::json(200, body)
    });
    let adapter = Arc::new(OpenResponsesAdapter::new(
        "ep",
        url,
        transport(),
        Arc::new(crate::auth::NoAuthSigner::localhost()),
    ));
    let guard = BudgetGuardInterceptor::new(None);
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenResponses)
                .with_billing_geo(Some("eu".into()))
                .with_chat(adapter.clone())
                .with_background(adapter),
        )
        .with_interceptor(guard.clone())
        .build();
    let ctx = CallContext::pinned("ep", "gpt-6.1-terra");
    let req = ChatRequest::new("gpt-6.1-terra", vec![Message::user("Q")])
        .with_max_output_tokens(1_000)
        .with_background(connectllm_core::BackgroundOptions::new());

    let submitted = client.submit_background(&ctx, req).await.unwrap();
    assert_eq!(submitted.state, BackgroundState::Queued);
    let done = client
        .retrieve_background(&ctx, "ep", "resp_bg")
        .await
        .unwrap();
    let usage = done.response.unwrap().usage;
    assert_eq!(usage.inference_geo.as_deref(), Some("eu"));
    // $0.70 with the 10% data-residency uplift.
    assert_eq!(usage.cost_microdollars, Some(770_000));
    assert_eq!(guard.spent_microdollars(), 770_000);
    assert_eq!(guard.reserved_microdollars(), 0);
}

#[test]
fn xai_tools_usage_and_pricing_are_provider_specific() {
    let adapter = OpenResponsesAdapter::new(
        "custom",
        "https://api.x.ai/v1",
        transport(),
        signer("api.x.ai"),
    );
    let model = "grok-4.7";
    let req = ChatRequest::new(model, vec![Message::user("Q")]).with_builtin_tools(vec![
        BuiltinTool::WebSearch {
            max_uses: None,
            allowed_domains: vec![],
            blocked_domains: vec!["example.org".into()],
            user_location: None,
        },
        BuiltinTool::CodeExecution {},
    ]);
    let (body, _) = adapter
        .build_request_body(&strict(model), &req, false)
        .unwrap();
    assert_eq!(
        body["tools"],
        json!([{"type":"web_search","excluded_domains":["example.org"]},{"type":"code_interpreter"}])
    );
    let reply = json!({"id":"r","status":"completed","model":model,"output":[{"type":"web_search_call"}],
        "usage":{"input_tokens":12,"output_tokens":4,"cost_in_usd_ticks":10001,
        "server_side_tool_usage_details":{"web_search_calls":2,"code_interpreter_calls":1}}});
    let parsed = adapter
        .parse_response_value(reply.clone(), None, 1, vec![])
        .unwrap();
    assert_eq!(parsed.usage.cost_microdollars, Some(2));
    assert_eq!(parsed.usage.server_tool_calls["web_search"], 2);
    assert_eq!(parsed.usage.server_tool_calls["code_execution"], 1);
    assert_eq!(
        responses()
            .parse_response_value(reply, None, 1, vec![])
            .unwrap()
            .usage
            .cost_microdollars,
        None
    );
    let catalog = crate::catalog::Catalog::builtin();
    let grok = catalog.resolve("xai-flagship").unwrap();
    assert_eq!(grok.id, model);
    assert_eq!(grok.capabilities.context_window, 500_000);
    let mut usage = connectllm_core::Usage::default();
    usage.input_tokens = 200_000;
    assert_eq!(
        usage.estimate_cost_microdollars(grok.pricing.as_ref().unwrap()),
        800_000
    );
}

#[test]
fn grok_encrypted_items_stay_with_the_issuing_provider() {
    let grok = OpenResponsesAdapter::new(
        "custom",
        "https://api.x.ai/v1",
        transport(),
        signer("api.x.ai"),
    );
    let openai = responses();
    for (source, other) in [(&grok, &openai), (&openai, &grok)] {
        let reply = json!({"id":"resp","status":"completed","output":[
            {"type":"reasoning","id":"r1","summary":[],"encrypted_content":"encrypted-reasoning"},
            {"type":"web_search_call","id":"w1","encrypted_content":"encrypted-tool"},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"visible"}]}
        ]});
        let parsed = source.parse_response_value(reply, None, 1, vec![]).unwrap();
        let req = ChatRequest::new("test", vec![parsed.message, Message::user("continue")]);
        let (same, _) = source
            .build_request_body(&strict("test"), &req, false)
            .unwrap();
        let (switched, _) = other
            .build_request_body(&strict("test"), &req, false)
            .unwrap();
        assert_eq!(same["input"][0]["encrypted_content"], "encrypted-reasoning");
        assert_eq!(same["input"][1]["encrypted_content"], "encrypted-tool");
        assert!(!switched.to_string().contains("encrypted-"));
        assert!(switched.to_string().contains("visible"));
    }
}
