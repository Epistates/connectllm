//! The per-model Claude rules on the Anthropic Messages and Bedrock Converse wires: sampling,
//! forced tool choice, thinking, prefill, cache breakpoints, server tools, MCP, opaque replay,
//! refusals and usage.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::protocols::anthropic::AnthropicStreamDecoder;
use crate::protocols::{AnthropicAdapter, BedrockConverseAdapter};
use connectllm_core::{
    BuiltinTool, CacheControl, CallContext, ChatRequest, ContentBlock, DegradationPolicy,
    FinishReason, LlmError, McpServerConfig, Message, ReasoningConfig, ReasoningEffort, Role,
    SecretString, StreamAccumulator, StreamEvent, ToolChoice, ToolDefinition, TrustedHostPolicy,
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

fn strict(model: &str) -> CallContext {
    CallContext::pinned("test", model)
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("test", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn ask(model: &str) -> ChatRequest {
    ChatRequest::new(model, vec![Message::user("Q")])
}

fn effort(effort: ReasoningEffort) -> ReasoningConfig {
    let mut config = ReasoningConfig::default();
    config.effort = Some(effort);
    config
}

fn encode(ctx: &CallContext, req: &ChatRequest) -> Result<(Value, Vec<String>), LlmError> {
    anthropic()
        .build_request_body(ctx, req, false)
        .map(|(body, _, warnings)| (body, warnings))
}

fn converse(ctx: &CallContext, req: &ChatRequest) -> Result<(Value, Vec<String>), LlmError> {
    bedrock()
        .build_converse_body(ctx, req)
        .map(|(body, _, warnings)| (body, warnings))
}

fn lookup_tool(schema: Value) -> ToolDefinition {
    ToolDefinition::new("lookup", schema)
}

fn decode(model: &str, sse: &str) -> Vec<StreamEvent> {
    let mut dec = AnthropicStreamDecoder::new("anthropic".into(), model.into(), None, Vec::new());
    let mut events: Vec<StreamEvent> = dec
        .push_bytes(sse.as_bytes())
        .into_iter()
        .map(Result::unwrap)
        .collect();
    events.extend(dec.finish().into_iter().map(Result::unwrap));
    events
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect()
}

#[test]
fn sampling_is_dropped_or_rejected_on_claude_4_7_and_later() {
    let mut req = ask("claude-opus-5-5").with_temperature(0.2).with_top_p(0.9);
    assert!(matches!(
        encode(&strict("claude-opus-5-5"), &req),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, warnings) = encode(&lenient("claude-opus-5-5"), &req).unwrap();
    assert!(body.get("temperature").is_none() && body.get("top_p").is_none());
    assert_eq!(warnings.iter().filter(|w| w.contains("rejects")).count(), 2);

    // Claude 4.6 still takes sampling when thinking is off.
    req.model = "claude-sonnet-4-6".into();
    let (body, _) = encode(&strict("claude-sonnet-4-6"), &req).unwrap();
    assert!((body["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);

    // The same table drives Bedrock.
    let mut req = ask("us.anthropic.claude-sonnet-5-5-v1:0").with_temperature(0.2);
    assert!(converse(&strict(&req.model), &req).is_err());
    let (body, _) = converse(&lenient(&req.model), &req).unwrap();
    assert!(body["inferenceConfig"].get("temperature").is_none());
    req.model = "us.anthropic.claude-sonnet-4-6".into();
    let (body, _) = converse(&strict(&req.model), &req).unwrap();
    assert!(body["inferenceConfig"]["temperature"].is_number());
}

#[test]
fn forced_tool_choice_becomes_auto_where_the_model_rejects_it() {
    let schema = json!({"type": "object", "properties": {"q": {"type": "string"}},
                        "required": ["q"], "additionalProperties": false});
    let req = ask("claude-opus-5-5")
        .with_tools(vec![lookup_tool(schema)])
        .with_tool_choice(ToolChoice::Named {
            name: "lookup".into(),
        });
    assert!(matches!(
        encode(&strict("claude-opus-5-5"), &req),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, warnings) = encode(&lenient("claude-opus-5-5"), &req).unwrap();
    assert_eq!(body["tool_choice"], json!({"type": "auto"}));
    assert_eq!(body["tools"][0]["strict"], true);
    assert!(warnings.iter().any(|w| w.contains("forced tool_choice")));

    // Opus 5 still takes a forced choice; thinking, on by default there, is turned off.
    let mut opus5 = req.clone();
    opus5.model = "claude-opus-5".into();
    let (body, _) = encode(&strict("claude-opus-5"), &opus5).unwrap();
    assert_eq!(
        body["tool_choice"],
        json!({"type": "tool", "name": "lookup"})
    );
    assert_eq!(body["thinking"], json!({"type": "disabled"}));

    // Bedrock: `any` becomes `auto` on Sonnet 5.5.
    let mut sonnet = ask("global.anthropic.claude-sonnet-5-5")
        .with_tools(vec![lookup_tool(json!({"type": "object"}))]);
    sonnet.tool_choice = Some(ToolChoice::Required);
    let (body, _) = converse(&lenient(&sonnet.model), &sonnet).unwrap();
    assert_eq!(body["toolConfig"]["toolChoice"], json!({"auto": {}}));
}

#[test]
fn parallel_tool_calls_false_disables_parallel_tool_use() {
    let req = ask("claude-opus-4-8")
        .with_tools(vec![lookup_tool(json!({"type": "object"}))])
        .with_parallel_tool_calls(false);
    let (body, _) = encode(&strict("claude-opus-4-8"), &req).unwrap();
    assert_eq!(
        body["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
}

#[test]
fn thinking_is_left_to_the_model_without_a_reasoning_config() {
    for model in ["claude-opus-4-8", "claude-opus-5-5", "claude-sonnet-5-5"] {
        let (body, warnings) = encode(&strict(model), &ask(model)).unwrap();
        assert!(body.get("thinking").is_none(), "{model}");
        assert!(body.get("output_config").is_none(), "{model}");
        assert!(warnings.is_empty(), "{model}");
    }
    let bedrock_model = "us.anthropic.claude-opus-4-8-v1:0";
    let (body, _) = converse(&strict(bedrock_model), &ask(bedrock_model)).unwrap();
    assert!(body.get("additionalModelRequestFields").is_none());
}

#[test]
fn effort_none_turns_thinking_off_with_each_models_switch() {
    let off = |model: &str| {
        let req = ask(model).with_reasoning(effort(ReasoningEffort::None));
        encode(&strict(model), &req).unwrap().0["thinking"].clone()
    };
    assert_eq!(off("claude-sonnet-5-5"), json!({"type": "between_tools"}));
    assert_eq!(off("claude-haiku-5-5"), json!({"type": "disabled"}));
    assert_eq!(off("claude-opus-4-8"), Value::Null);

    let req = ask("claude-opus-5-5").with_reasoning(effort(ReasoningEffort::None));
    assert!(encode(&strict("claude-opus-5-5"), &req).is_err());
    let (body, warnings) = encode(&lenient("claude-opus-5-5"), &req).unwrap();
    assert_eq!(body["output_config"]["effort"], "low");
    assert!(body.get("thinking").is_none());
    assert!(!warnings.is_empty());

    let model = "us.anthropic.claude-sonnet-5-5";
    let req = ask(model).with_reasoning(effort(ReasoningEffort::None));
    let (body, _) = converse(&strict(model), &req).unwrap();
    assert_eq!(
        body["additionalModelRequestFields"]["thinking"],
        json!({"type": "between_tools"})
    );
}

#[test]
fn include_thoughts_asks_for_summarized_thinking() {
    let mut config = effort(ReasoningEffort::High);
    config.include_thoughts = Some(true);
    let req = ask("claude-opus-4-8").with_reasoning(config.clone());
    let (body, _) = encode(&strict("claude-opus-4-8"), &req).unwrap();
    assert_eq!(
        body["thinking"],
        json!({"type": "adaptive", "display": "summarized"})
    );
    assert_eq!(body["output_config"]["effort"], "high");

    let model = "us.anthropic.claude-opus-4-8-v1:0";
    let req = ask(model).with_reasoning(config);
    let (body, _) = converse(&strict(model), &req).unwrap();
    assert_eq!(
        body["additionalModelRequestFields"]["thinking"]["display"],
        "summarized"
    );
    assert_eq!(body["outputConfig"]["effort"], "high");
}

#[test]
fn prefill_is_rejected_on_4_6_and_later_but_pause_turn_replay_is_not() {
    let prefill = ChatRequest::new(
        "claude-opus-4-8",
        vec![
            Message::user("Q"),
            Message::new(Role::Assistant, vec![ContentBlock::text("{")]),
        ],
    );
    assert!(encode(&strict("claude-opus-4-8"), &prefill).is_err());
    let (body, warnings) = encode(&lenient("claude-opus-4-8"), &prefill).unwrap();
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert!(warnings.iter().any(|w| w.contains("prefill")));

    // Claude 4.5 still takes a prefill.
    let mut old = prefill.clone();
    old.model = "claude-haiku-4-5".into();
    let (body, _) = encode(&strict("claude-haiku-4-5"), &old).unwrap();
    assert_eq!(body["messages"].as_array().unwrap().len(), 2);

    // A paused turn ends in server tool blocks and goes back as the last message.
    let server_call = json!({"type": "server_tool_use", "id": "srvtoolu_1",
                             "name": "web_search", "input": {"query": "rust"}});
    let paused = ChatRequest::new(
        "claude-opus-4-8",
        vec![
            Message::user("Q"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::text("Searching."),
                    ContentBlock::opaque("anthropic", server_call.clone()),
                ],
            ),
        ],
    );
    let (body, warnings) = encode(&strict("claude-opus-4-8"), &paused).unwrap();
    assert_eq!(body["messages"][1]["content"][1], server_call);
    assert!(warnings.is_empty());

    let model = "us.anthropic.claude-opus-4-8-v1:0";
    let mut converse_prefill = prefill.clone();
    converse_prefill.model = model.into();
    assert!(converse(&strict(model), &converse_prefill).is_err());
}

#[test]
fn at_most_four_cache_breakpoints_keep_the_last_four() {
    let cached = |text: &str| ContentBlock::text_cached(text, CacheControl::default());
    let mut tool = lookup_tool(json!({"type": "object"}));
    tool.cache_control = Some(CacheControl::default());
    let req = ChatRequest::new(
        "claude-opus-4-8",
        vec![
            Message::new(Role::System, vec![cached("sys")]),
            Message::new(Role::User, vec![cached("a"), cached("b"), cached("c")]),
        ],
    )
    .with_tools(vec![tool]);
    let err = encode(&strict("claude-opus-4-8"), &req).unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    let (body, warnings) = encode(&lenient("claude-opus-4-8"), &req).unwrap();
    assert!(body["tools"][0].get("cache_control").is_none());
    assert!(body["system"][0]["cache_control"].is_object());
    for i in 0..3 {
        assert!(body["messages"][0]["content"][i]["cache_control"].is_object());
    }
    assert!(warnings.iter().any(|w| w.contains("cache breakpoints")));

    let model = "us.anthropic.claude-opus-4-8-v1:0";
    let mut converse_req = req.clone();
    converse_req.model = model.into();
    let (body, _) = converse(&lenient(model), &converse_req).unwrap();
    let points = |v: &Value| {
        v.as_array()
            .map(|a| a.iter().filter(|b| b.get("cachePoint").is_some()).count())
            .unwrap_or(0)
    };
    assert_eq!(points(&body["toolConfig"]["tools"]), 0);
    assert_eq!(points(&body["system"]), 1);
    assert_eq!(points(&body["messages"][0]["content"]), 3);
}

#[test]
fn builtin_tools_map_to_anthropic_server_tools_by_model_version() {
    let req = |model: &str| {
        ask(model)
            .with_builtin_tool(BuiltinTool::WebSearch {
                max_uses: Some(3),
                allowed_domains: vec!["docs.rs".into()],
                blocked_domains: Vec::new(),
                user_location: None,
            })
            .with_builtin_tool(BuiltinTool::WebFetch {
                max_uses: None,
                allowed_domains: Vec::new(),
                blocked_domains: Vec::new(),
            })
            .with_builtin_tool(BuiltinTool::CodeExecution {})
            .with_builtin_tool(BuiltinTool::Provider {
                provider: "anthropic".into(),
                spec: json!({"type": "tool_search_tool_regex_20251119",
                             "name": "tool_search_tool_regex"}),
            })
    };
    let (body, warnings) = encode(&strict("claude-opus-4-8"), &req("claude-opus-4-8")).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(
        body["tools"],
        json!([
            {"type": "web_search_20260318", "name": "web_search", "max_uses": 3,
             "allowed_domains": ["docs.rs"]},
            {"type": "web_fetch_20260318", "name": "web_fetch"},
            {"type": "code_execution_20260521", "name": "code_execution"},
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
        ])
    );
    let (old, _) = encode(&strict("claude-haiku-4-5"), &req("claude-haiku-4-5")).unwrap();
    assert_eq!(old["tools"][0]["type"], "web_search_20250305");
    assert_eq!(old["tools"][1]["type"], "web_fetch_20250910");

    let file_search = ask("claude-opus-4-8").with_builtin_tool(BuiltinTool::FileSearch {
        vector_store_ids: vec!["vs_1".into()],
        max_num_results: None,
    });
    assert!(matches!(
        encode(&strict("claude-opus-4-8"), &file_search),
        Err(LlmError::UnsupportedCapability { capability, .. }) if capability.contains("file_search")
    ));
    let (body, warnings) = encode(&lenient("claude-opus-4-8"), &file_search).unwrap();
    assert!(body.get("tools").is_none());
    assert!(warnings.iter().any(|w| w.contains("file_search")));
}

#[test]
fn mcp_servers_get_a_toolset_each() {
    let mut req = ask("claude-opus-4-8")
        .with_mcp_server(McpServerConfig::new("docs", "https://mcp.example.com/sse"));
    req.extra_params.insert(
        "mcp_servers".into(),
        json!([{"type": "url", "url": "https://other.example.com", "name": "other"}]),
    );
    let (body, _) = encode(&strict("claude-opus-4-8"), &req).unwrap();
    assert_eq!(
        body["tools"],
        json!([
            {"type": "mcp_toolset", "mcp_server_name": "docs"},
            {"type": "mcp_toolset", "mcp_server_name": "other"}
        ])
    );
    assert_eq!(body["mcp_servers"].as_array().unwrap().len(), 2);
    let headers = anthropic().request_headers(&req);
    assert!(
        headers
            .iter()
            .any(|(k, v)| k == "anthropic-beta" && v == "mcp-client-2025-11-20")
    );
}

#[test]
fn a_callers_mcp_toolset_is_not_duplicated() {
    let explicit = json!({"type": "mcp_toolset", "mcp_server_name": "docs",
        "default_config": {"enabled": false}, "configs": {"search": {"enabled": true}}});
    let req = ask("claude-opus-4-8")
        .with_mcp_server(McpServerConfig::new("docs", "https://mcp.example.com/sse"))
        .with_mcp_server(McpServerConfig::new("wiki", "https://wiki.example.com/sse"))
        .with_builtin_tool(BuiltinTool::Provider {
            provider: "anthropic".into(),
            spec: explicit.clone(),
        });
    let (body, _) = encode(&strict("claude-opus-4-8"), &req).unwrap();
    assert_eq!(
        body["tools"],
        json!([explicit, {"type": "mcp_toolset", "mcp_server_name": "wiki"}])
    );
    assert_eq!(body["mcp_servers"].as_array().unwrap().len(), 2);
}

#[test]
fn service_options_map_to_anthropic_fields() {
    let req = ask("claude-opus-5-5")
        .with_speed("fast")
        .with_inference_geo("us")
        .with_service_tier("standard_only")
        .with_safety_identifier("user-hash");
    let (body, warnings) = encode(&strict("claude-opus-5-5"), &req).unwrap();
    assert_eq!(body["speed"], "fast");
    assert_eq!(body["inference_geo"], "us");
    assert_eq!(body["service_tier"], "standard_only");
    assert_eq!(body["metadata"], json!({"user_id": "user-hash"}));
    assert!(warnings.is_empty());
    assert!(
        !anthropic()
            .request_headers(&req)
            .iter()
            .any(|(k, _)| k == "anthropic-beta")
    );

    // Fast mode is a research preview behind a beta on Opus 5 and absent on Opus 4.8.
    let opus5 = ask("claude-opus-5").with_speed("fast");
    assert!(
        anthropic()
            .request_headers(&opus5)
            .iter()
            .any(|(k, v)| k == "anthropic-beta" && v.contains("fast-mode-2026-02-01"))
    );
    let opus48 = ask("claude-opus-4-8").with_speed("fast");
    assert!(encode(&strict("claude-opus-4-8"), &opus48).is_err());

    // Priority Tier doesn't serve the 5.x models; `auto` is their default anyway.
    let priority = ask("claude-sonnet-5-5").with_service_tier("priority");
    assert!(encode(&strict("claude-sonnet-5-5"), &priority).is_err());
    let auto = ask("claude-sonnet-5-5").with_service_tier("auto");
    assert!(encode(&strict("claude-sonnet-5-5"), &auto).unwrap().0["service_tier"].is_null());
    let auto = ask("claude-opus-4-8").with_service_tier("priority");
    assert_eq!(
        encode(&strict("claude-opus-4-8"), &auto).unwrap().0["service_tier"],
        "auto"
    );

    // Bedrock has neither fast mode nor inference_geo.
    let model = "us.anthropic.claude-opus-4-8-v1:0";
    let mut bedrock_req = ask(model).with_inference_geo("us");
    assert!(converse(&strict(model), &bedrock_req).is_err());
    bedrock_req.inference_geo = None;
    bedrock_req.speed = Some("fast".into());
    assert!(converse(&lenient(model), &bedrock_req).unwrap().1.len() == 1);
}

#[test]
fn eager_input_streaming_is_set_only_for_first_party_non_strict_streamed_tools() {
    let req = ask("claude-opus-4-8").with_tools(vec![lookup_tool(json!({"type": "object"}))]);
    let (streamed, _, _) = anthropic()
        .build_request_body(&strict("claude-opus-4-8"), &req, true)
        .unwrap();
    assert_eq!(streamed["tools"][0]["eager_input_streaming"], true);
    let (unary, _) = encode(&strict("claude-opus-4-8"), &req).unwrap();
    assert!(unary["tools"][0].get("eager_input_streaming").is_none());

    // Strict tools keep the API's input validation, so they never stream eagerly.
    let mut strict_tool = lookup_tool(json!({"type": "object", "additionalProperties": false}));
    strict_tool.strict = true;
    let strict_req = ask("claude-opus-4-8").with_tools(vec![strict_tool]);
    let (streamed, _, _) = anthropic()
        .build_request_body(&strict("claude-opus-4-8"), &strict_req, true)
        .unwrap();
    assert!(streamed["tools"][0].get("eager_input_streaming").is_none());

    // Proxies and Anthropic-compatible hosts never receive the field.
    let proxy = AnthropicAdapter::new(
        "proxy",
        "https://llm-proxy.example.com",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            SecretString::from("k"),
            TrustedHostPolicy::https_hosts(["llm-proxy.example.com"]),
        )),
    );
    let (streamed, _, _) = proxy
        .build_request_body(&strict("claude-opus-4-8"), &req, true)
        .unwrap();
    assert!(streamed["tools"][0].get("eager_input_streaming").is_none());
}

#[test]
fn refusal_maps_to_refusal_with_stop_details() {
    let details = json!({"type": "refusal", "category": "cyber", "explanation": "x"});
    let body = json!({
        "id": "msg_1", "model": "claude-opus-5-5", "stop_reason": "refusal",
        "stop_details": details,
        "content": [], "usage": {"input_tokens": 5, "output_tokens": 0}
    });
    let resp = anthropic()
        .parse_response(body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Refusal);
    assert_eq!(resp.meta.stop_details, Some(details.clone()));

    let events = decode(
        "claude-opus-5-5",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "m", "model": "claude-opus-5-5",
                   "usage": {"input_tokens": 5}}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "refusal",
                   "stop_details": details}, "usage": {"output_tokens": 1}}),
            json!({"type": "message_stop"}),
        ]),
    );
    let Some(StreamEvent::MessageEnd {
        finish_reason,
        meta,
        ..
    }) = events.last()
    else {
        panic!("{events:?}");
    };
    assert_eq!(*finish_reason, FinishReason::Refusal);
    assert_eq!(meta.stop_details, Some(details));
}

#[test]
fn the_stop_sequence_that_fired_is_kept() {
    let body = json!({
        "id": "msg_1", "model": "claude-opus-5-5", "stop_reason": "stop_sequence",
        "stop_sequence": "END",
        "content": [{"type": "text", "text": "done"}],
        "usage": {"input_tokens": 5, "output_tokens": 1}
    });
    let resp = anthropic()
        .parse_response(body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.meta.stop_sequence.as_deref(), Some("END"));

    let events = decode(
        "claude-opus-5-5",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "m", "model": "claude-opus-5-5",
                   "usage": {"input_tokens": 5}}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "stop_sequence",
                   "stop_sequence": "END"}, "usage": {"output_tokens": 1}}),
            json!({"type": "message_stop"}),
        ]),
    );
    let Some(StreamEvent::MessageEnd { meta, .. }) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(meta.stop_sequence.as_deref(), Some("END"));

    // A turn that ended for another reason has none.
    let plain = json!({
        "id": "msg_2", "model": "claude-opus-5-5", "stop_reason": "end_turn",
        "stop_sequence": null, "content": [], "usage": {"input_tokens": 5, "output_tokens": 0}
    });
    let resp = anthropic()
        .parse_response(plain.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.meta.stop_sequence, None);
}

#[test]
fn usage_reports_server_tool_calls_and_billing_mode() {
    let body = json!({
        "id": "msg_1", "model": "claude-opus-5-5", "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 10, "output_tokens": 2,
                  "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 1,
                                      "code_execution_requests": 0},
                  "speed": "fast", "service_tier": "standard", "inference_geo": "us"}
    });
    let resp = anthropic()
        .parse_response(body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    let usage = &resp.usage;
    assert_eq!(usage.server_tool_calls.get("web_search"), Some(&2));
    assert_eq!(usage.server_tool_calls.get("web_fetch"), Some(&1));
    assert!(!usage.server_tool_calls.contains_key("code_execution"));
    assert_eq!(usage.speed.as_deref(), Some("fast"));
    assert_eq!(usage.service_tier.as_deref(), Some("standard"));
    assert_eq!(usage.inference_geo.as_deref(), Some("us"));
}

/// Web search and MCP blocks from the documented SSE shapes: one `OpaqueBlock` each, no
/// client tool events, and the folded response replays them verbatim on the next request.
#[test]
fn server_tool_and_mcp_blocks_stream_as_opaque_and_replay_verbatim() {
    let result = json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
                        "content": [{"type": "web_search_result", "title": "T",
                                     "url": "https://example.com", "encrypted_content": "E",
                                     "page_age": null}]});
    let mcp_result = json!({"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1",
                            "is_error": false, "content": [{"type": "text", "text": "Hello"}]});
    let events = decode(
        "claude-opus-5-5",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "m", "model": "claude-opus-5-5",
                   "usage": {"input_tokens": 5}}}),
            json!({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "server_tool_use", "id": "srvtoolu_1",
                                     "name": "web_search", "input": {}}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "input_json_delta", "partial_json": "{\"query\": "}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "input_json_delta", "partial_json": "\"rust\"}"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "content_block_start", "index": 1, "content_block": result}),
            json!({"type": "content_block_stop", "index": 1}),
            json!({"type": "content_block_start", "index": 2,
                   "content_block": {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "echo",
                                     "server_name": "docs", "input": {}}}),
            json!({"type": "content_block_delta", "index": 2,
                   "delta": {"type": "input_json_delta", "partial_json": "{\"text\": \"hi\"}"}}),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "content_block_start", "index": 3, "content_block": mcp_result}),
            json!({"type": "content_block_stop", "index": 3}),
            json!({"type": "content_block_start", "index": 4,
                   "content_block": {"type": "text", "text": "", "citations": []}}),
            json!({"type": "content_block_delta", "index": 4,
                   "delta": {"type": "citations_delta", "citation": {
                       "type": "web_search_result_location", "url": "https://example.com",
                       "title": "T", "cited_text": "x", "encrypted_index": "i"}}}),
            json!({"type": "content_block_delta", "index": 4,
                   "delta": {"type": "text_delta", "text": "Done."}}),
            json!({"type": "content_block_stop", "index": 4}),
            json!({"type": "message_delta", "delta": {"stop_reason": "pause_turn"},
                   "usage": {"output_tokens": 9, "server_tool_use": {"web_search_requests": 1}}}),
            json!({"type": "message_stop"}),
        ]),
    );
    assert!(!events.iter().any(|e| matches!(
        e,
        StreamEvent::ToolUseStart { .. }
            | StreamEvent::ToolUseInputDelta { .. }
            | StreamEvent::ToolUseEnd { .. }
    )));
    let opaque: Vec<&Value> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::OpaqueBlock { provider, item, .. } if provider == "anthropic" => {
                Some(item)
            }
            _ => None,
        })
        .collect();
    assert_eq!(opaque.len(), 4);
    assert_eq!(opaque[0]["input"], json!({"query": "rust"}));
    assert_eq!(*opaque[1], result);
    assert_eq!(opaque[2]["input"], json!({"text": "hi"}));
    assert_eq!(*opaque[3], mcp_result);
    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::Citation { block_index: 4, url: Some(url), .. } if url == "https://example.com"
    )));

    let mut acc = StreamAccumulator::new();
    for event in &events {
        acc.push(event);
    }
    let resp = acc.finish();
    assert_eq!(resp.finish_reason, FinishReason::PauseTurn);
    assert_eq!(resp.usage.server_tool_calls.get("web_search"), Some(&1));
    assert!(resp.tool_uses().is_empty());

    // Continue the paused turn: the assistant message goes back verbatim.
    let next = ChatRequest::new(
        "claude-opus-5-5",
        vec![Message::user("Q"), resp.message.clone()],
    );
    let (body, _) = encode(&strict("claude-opus-5-5"), &next).unwrap();
    let replayed = body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(replayed[0]["type"], "server_tool_use");
    assert_eq!(replayed[0]["input"], json!({"query": "rust"}));
    assert_eq!(replayed[1], result);
    assert_eq!(replayed[3], mcp_result);
    // The citation streamed with the text goes back with it.
    assert_eq!(
        replayed[4],
        json!({"type": "text", "text": "Done.", "citations": [{
            "type": "web_search_result_location", "url": "https://example.com",
            "title": "T", "cited_text": "x", "encrypted_index": "i"}]})
    );
    assert!(!replayed.iter().any(|b| b["type"] == "tool_result"));
}

#[test]
fn nova_high_reasoning_drops_sampling_and_max_tokens() {
    let model = "us.amazon.nova-2-lite-v1:0";
    let req = ask(model)
        .with_temperature(0.7)
        .with_max_output_tokens(1000)
        .with_reasoning(effort(ReasoningEffort::High));
    assert!(converse(&strict(model), &req).is_err());
    let (body, warnings) = converse(&lenient(model), &req).unwrap();
    assert!(body.get("inferenceConfig").is_none());
    assert_eq!(warnings.len(), 2);
    assert_eq!(
        body["additionalModelRequestFields"]["reasoningConfig"]["maxReasoningEffort"],
        "high"
    );
    // Lower effort keeps them.
    let low = ask(model)
        .with_temperature(0.7)
        .with_reasoning(effort(ReasoningEffort::Low));
    let (body, _) = converse(&strict(model), &low).unwrap();
    assert!(body["inferenceConfig"]["temperature"].is_number());
}

#[test]
fn bedrock_reports_the_service_tier_that_served_the_call() {
    let body = json!({
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
        "serviceTier": {"type": "flex"}
    });
    let resp = bedrock()
        .parse_converse_response("m", body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.usage.service_tier.as_deref(), Some("flex"));
}
