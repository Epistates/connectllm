//! Anthropic context management and server-side refusal fallbacks on the Messages wire:
//! `context_management` edits, on-demand `compaction`, `fallbacks`, their beta flags, the
//! blocks they produce, what the response reports, and how the other adapters refuse them.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::protocols::anthropic::AnthropicStreamDecoder;
use crate::protocols::{AnthropicAdapter, BedrockConverseAdapter, OpenAiChatAdapter};
use connectllm_core::{
    CallContext, ChatRequest, CompactionRequest, ContentBlock, ContextEdit, ContextTrigger,
    DegradationPolicy, FallbackModel, FinishReason, LlmError, Message, ModelPricing,
    ReasoningConfig, ReasoningEffort, RefusalFallbacks, Role, SecretString, StreamAccumulator,
    StreamEvent, ThinkingKeep, ToolChoice, ToolDefinition, TrustedHostPolicy,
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

fn encode(ctx: &CallContext, req: &ChatRequest) -> Result<(Value, Vec<String>), LlmError> {
    anthropic()
        .build_request_body(ctx, req, false)
        .map(|(body, _, warnings)| (body, warnings))
}

fn betas(adapter: &AnthropicAdapter, req: &ChatRequest) -> Option<String> {
    adapter
        .request_headers(req)
        .into_iter()
        .find(|(name, _)| name == "anthropic-beta")
        .map(|(_, value)| value)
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

fn effort(effort: ReasoningEffort) -> ReasoningConfig {
    let mut config = ReasoningConfig::default();
    config.effort = Some(effort);
    config
}

/// Claude Fable 5.2 at $8/$40 and Claude Opus 4.8 at $5/$25 per million tokens.
fn price_of(model: &str) -> Option<ModelPricing> {
    match model {
        "claude-fable-5-2" => Some(ModelPricing::new(8_000_000, 40_000_000)),
        "claude-opus-4-8" => Some(ModelPricing::new(5_000_000, 25_000_000)),
        _ => None,
    }
}

#[test]
fn context_edits_encode_with_thinking_first_and_merge_their_betas() {
    let mut req = ask("claude-opus-4-8")
        .with_context_edit(ContextEdit::Compact {
            trigger_input_tokens: Some(100_000),
            instructions: Some("Keep the plan.".into()),
            pause_after_compaction: true,
        })
        .with_context_edit(ContextEdit::ClearToolUses {
            trigger: Some(ContextTrigger::ToolUses(8)),
            keep_tool_uses: Some(2),
            clear_at_least_input_tokens: Some(5_000),
            exclude_tools: vec!["memory".into()],
            clear_tool_inputs: true,
        })
        .with_context_edit(ContextEdit::clear_thinking(ThinkingKeep::Turns(2)));
    req.reasoning = Some(effort(ReasoningEffort::High));
    let (body, warnings) = encode(&strict(&req.model), &req).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        body["context_management"],
        json!({"edits": [
            {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 2}},
            {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 100_000},
             "instructions": "Keep the plan.", "pause_after_compaction": true},
            {"type": "clear_tool_uses_20250919", "trigger": {"type": "tool_uses", "value": 8},
             "keep": {"type": "tool_uses", "value": 2},
             "clear_at_least": {"type": "input_tokens", "value": 5_000},
             "exclude_tools": ["memory"], "clear_tool_inputs": true},
        ]})
    );
    assert!(body.get("compaction").is_none() && body.get("fallbacks").is_none());

    // Configured betas (one a comma-separated list) come first and are not repeated.
    let adapter = anthropic().with_beta_headers(vec![
        "files-api-2025-04-14, context-management-2025-06-27".into(),
    ]);
    assert_eq!(
        betas(&adapter, &req).as_deref(),
        Some("files-api-2025-04-14,context-management-2025-06-27,compact-2026-01-12")
    );
    // No edit, no flag.
    assert_eq!(betas(&anthropic(), &ask("claude-opus-4-8")), None);

    // Defaults leave the provider's values; `keep: "all"` is a string.
    let req = ask("claude-opus-4-8")
        .with_context_edit(ContextEdit::compact())
        .with_context_edit(ContextEdit::clear_tool_uses())
        .with_context_edit(ContextEdit::clear_thinking(ThinkingKeep::All));
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(
        body["context_management"]["edits"],
        json!([
            {"type": "clear_thinking_20251015", "keep": "all"},
            {"type": "compact_20260112"},
            {"type": "clear_tool_uses_20250919"},
        ])
    );
}

#[test]
fn compaction_follows_the_model_table_and_the_minimum_trigger() {
    let low = ContextEdit::Compact {
        trigger_input_tokens: Some(10_000),
        instructions: None,
        pause_after_compaction: false,
    };
    let req = ask("claude-opus-4-8").with_context_edit(low.clone());
    assert!(matches!(
        encode(&strict(&req.model), &req),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, warnings) = encode(&lenient(&req.model), &req).unwrap();
    assert_eq!(
        body["context_management"]["edits"][0]["trigger"],
        json!({"type": "input_tokens", "value": 50_000})
    );
    assert!(warnings.iter().any(|w| w.contains("raised 10000")));

    // Claude Sonnet 4.5 has no compaction: the edit fails or is dropped, with no flag, while
    // context editing still applies.
    let req = ask("claude-sonnet-4-5")
        .with_context_edit(ContextEdit::compact())
        .with_context_edit(ContextEdit::clear_tool_uses());
    assert!(matches!(
        encode(&strict(&req.model), &req),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, warnings) = encode(&lenient(&req.model), &req).unwrap();
    assert_eq!(
        body["context_management"],
        json!({"edits": [{"type": "clear_tool_uses_20250919"}]})
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("no server-side compaction"))
    );
    assert_eq!(
        betas(&anthropic(), &req).as_deref(),
        Some("context-management-2025-06-27")
    );

    // An unknown model is passed through for the API to judge.
    let req = ask("claude-next").with_context_edit(ContextEdit::compact());
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(
        body["context_management"]["edits"][0]["type"],
        "compact_20260112"
    );
    assert_eq!(
        betas(&anthropic(), &req).as_deref(),
        Some("compact-2026-01-12")
    );

    // A raw Anthropic edit goes out as written.
    let raw = json!({"type": "clear_tool_uses_20250919", "clear_tool_inputs": ["bash"]});
    let req = ask("claude-opus-4-8").with_context_edit(ContextEdit::Provider {
        provider: "anthropic".into(),
        spec: raw.clone(),
    });
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(body["context_management"]["edits"], json!([raw]));
    assert_eq!(
        betas(&anthropic(), &req).as_deref(),
        Some("context-management-2025-06-27")
    );
}

#[test]
fn on_demand_compaction_leaves_out_what_the_api_rejects() {
    let mut req = ask("claude-opus-4-8")
        .with_compaction(CompactionRequest::new().with_instructions("Keep file paths."))
        .with_context_edit(ContextEdit::clear_tool_uses());
    req.stop_sequences = vec!["END".into()];
    req.tools = vec![ToolDefinition::new("lookup", json!({"type": "object"}))];
    req.tool_choice = Some(ToolChoice::Required);
    let (body, warnings) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(
        body["compaction"],
        json!({"type": "summarize", "instructions": "Keep file paths."})
    );
    for key in ["context_management", "stop_sequences", "tool_choice"] {
        assert!(body.get(key).is_none(), "{key} in {body}");
    }
    assert_eq!(warnings.len(), 3, "{warnings:?}");
    assert_eq!(
        betas(&anthropic(), &req).as_deref(),
        Some("compact-2026-09-04")
    );

    // On a model without compaction a reply is no summary, so it fails whatever the policy.
    let req = ask("claude-haiku-4-5").with_compaction(CompactionRequest::new());
    for ctx in [strict(&req.model), lenient(&req.model)] {
        assert!(matches!(
            encode(&ctx, &req),
            Err(LlmError::UnsupportedCapability { .. })
        ));
    }
}

#[test]
fn compaction_blocks_in_history_replay_verbatim_with_their_beta() {
    let signed = json!({"type": "compaction", "content": "Summary.", "signature": "c2ln"});
    let unsigned = json!({"type": "compaction", "content": "Older summary.",
                          "cache_control": {"type": "ephemeral"}});
    for (block, beta) in [
        (signed, "compact-2026-09-04"),
        (unsigned, "compact-2026-01-12"),
    ] {
        let req = ChatRequest::new(
            "claude-opus-5-5",
            vec![
                Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::opaque("anthropic", block.clone()),
                        ContentBlock::text("Done."),
                    ],
                ),
                Message::user("Next."),
            ],
        );
        let (body, warnings) = encode(&strict(&req.model), &req).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(body["messages"][0]["content"][0], block);
        assert_eq!(betas(&anthropic(), &req).as_deref(), Some(beta));
    }
}

#[test]
fn threshold_compaction_response_reports_iterations_and_bills_them() {
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-4-8",
        "content": [
            {"type": "compaction", "content": "Summary of the earlier conversation."},
            {"type": "text", "text": "Continuing."}
        ],
        "stop_reason": "end_turn",
        "context_management": {"applied_edits": [
            {"type": "clear_thinking_20251015", "cleared_thinking_turns": 3,
             "cleared_input_tokens": 15_000},
            {"type": "clear_tool_uses_20250919", "cleared_tool_uses": 8,
             "cleared_input_tokens": 50_000}
        ]},
        "usage": {
            "input_tokens": 23_000, "output_tokens": 1_000,
            "iterations": [
                {"type": "compaction", "input_tokens": 180_000, "output_tokens": 3_500},
                {"type": "message", "input_tokens": 23_000, "output_tokens": 1_000}
            ]
        }
    });
    let resp = anthropic()
        .parse_response(body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert!(matches!(
        &resp.message.content[0],
        ContentBlock::Opaque { provider, item } if provider == "anthropic"
            && item["type"] == "compaction"
    ));
    let usage = &resp.usage;
    assert_eq!(usage.iterations.len(), 2);
    assert_eq!(usage.iterations[0].kind, "compaction");
    assert_eq!(usage.iterations[0].usage.input_tokens, 180_000);
    assert_eq!(usage.total_tokens(), 24_000);
    assert_eq!(usage.billed_tokens(), 207_500);
    // Both passes at Opus 4.8 rates: 203,000 in at $5, 4,500 out at $25.
    let opus = price_of("claude-opus-4-8").unwrap();
    assert_eq!(
        usage.estimate_cost_microdollars(&opus),
        203_000 * 5 + 4_500 * 25
    );
    assert!(!resp.meta.served_by_fallback);
    let edits = &resp.meta.applied_context_edits;
    assert_eq!(edits.len(), 2);
    assert_eq!(edits[0].kind, "clear_thinking_20251015");
    assert_eq!(edits[0].cleared_thinking_turns, Some(3));
    assert_eq!(edits[0].cleared_input_tokens, 15_000);
    assert_eq!(edits[1].cleared_tool_uses, Some(8));

    // The paused form stops after the summary.
    let mut paused = body.clone();
    paused["stop_reason"] = json!("compaction");
    paused["content"] = json!([{"type": "compaction", "content": "Summary."}]);
    let resp = anthropic()
        .parse_response(paused.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Compaction);
}

#[test]
fn threshold_compaction_streams_one_block_and_the_applied_edits() {
    let events = decode(
        "claude-opus-4-8",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-opus-4-8",
                   "usage": {"input_tokens": 23_000, "output_tokens": 1}}}),
            json!({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "compaction", "content": null}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "compaction_delta", "content": "Summary.",
                             "encrypted_content": "ZW5j"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "content_block_start", "index": 1,
                   "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 1,
                   "delta": {"type": "text_delta", "text": "Continuing."}}),
            json!({"type": "content_block_stop", "index": 1}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                   "context_management": {"applied_edits": [
                       {"type": "clear_tool_uses_20250919", "cleared_tool_uses": 4,
                        "cleared_input_tokens": 9_000}]},
                   "usage": {"output_tokens": 1_000, "iterations": [
                       {"type": "compaction", "input_tokens": 180_000, "output_tokens": 3_500},
                       {"type": "message", "input_tokens": 23_000, "output_tokens": 1_000}]}}),
            json!({"type": "message_stop"}),
        ]),
    );
    let opaque: Vec<&Value> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::OpaqueBlock { item, .. } => Some(item),
            _ => None,
        })
        .collect();
    assert_eq!(
        opaque,
        [&json!({"type": "compaction", "content": "Summary.", "encrypted_content": "ZW5j"})]
    );
    let Some(StreamEvent::MessageEnd { usage, meta, .. }) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(usage.iterations.len(), 2);
    assert_eq!(usage.billed_tokens(), 207_500);
    assert_eq!(meta.applied_context_edits.len(), 1);
    assert_eq!(meta.applied_context_edits[0].cleared_tool_uses, Some(4));

    // The folded response keeps the block for the next turn.
    let mut acc = StreamAccumulator::new();
    for event in &events {
        acc.push(event);
    }
    let resp = acc.finish();
    assert!(matches!(
        &resp.message.content[0],
        ContentBlock::Opaque { item, .. } if item["content"] == "Summary."
    ));
}

#[test]
fn on_demand_compaction_streams_the_block_whole() {
    let block = json!({"type": "compaction", "content": "Summary.", "signature": "c2ln"});
    let events = decode(
        "claude-opus-5-5",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-opus-5-5",
                   "usage": {"input_tokens": 0, "output_tokens": 0}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": block}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_delta", "delta": {"stop_reason": "compaction"},
                   "usage": {"input_tokens": 0, "output_tokens": 0, "iterations": [
                       {"type": "compaction", "input_tokens": 120_000, "output_tokens": 2_000}]}}),
            json!({"type": "message_stop"}),
        ]),
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::OpaqueBlock { item, .. } if *item == block))
    );
    let Some(StreamEvent::MessageEnd {
        finish_reason,
        usage,
        ..
    }) = events.last()
    else {
        panic!("{events:?}");
    };
    assert_eq!(*finish_reason, FinishReason::Compaction);
    assert_eq!(usage.total_tokens(), 0);
    assert_eq!(usage.billed_tokens(), 122_000);
}

#[test]
fn refusal_fallbacks_encode_per_model_settings_and_their_beta() {
    let req = ask("claude-fable-5-2").with_refusal_fallbacks(RefusalFallbacks::Default);
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(body["fallbacks"], json!("default"));
    assert_eq!(
        betas(&anthropic(), &req).as_deref(),
        Some("server-side-fallback-2026-07-01")
    );

    let mut opus = FallbackModel::new("claude-opus-4-8");
    opus.max_output_tokens = Some(8_000);
    opus.reasoning = Some(effort(ReasoningEffort::High));
    let mut sonnet = FallbackModel::new("claude-sonnet-4-6");
    sonnet.speed = Some("fast".into());
    let req = ask("claude-fable-5-2")
        .with_max_output_tokens(16_000)
        .with_refusal_fallbacks(RefusalFallbacks::Models(vec![opus, sonnet]));
    let (body, warnings) = encode(&strict(&req.model), &req).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        body["fallbacks"],
        json!([
            {"model": "claude-opus-4-8", "max_tokens": 8_000,
             "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
            {"model": "claude-sonnet-4-6", "speed": "fast"},
        ])
    );

    // A configured fallback beta (the list-only one) is the caller's choice.
    let adapter = anthropic().with_beta_headers(vec!["server-side-fallback-2026-06-01".into()]);
    assert_eq!(
        betas(&adapter, &req).as_deref(),
        Some("server-side-fallback-2026-06-01")
    );

    // More than three is invalid; Haiku 5.5 has no server-side fallback.
    let four = (0..4)
        .map(|_| FallbackModel::new("claude-opus-4-8"))
        .collect();
    let req = ask("claude-fable-5-2").with_refusal_fallbacks(RefusalFallbacks::Models(four));
    assert!(matches!(
        encode(&lenient(&req.model), &req),
        Err(LlmError::InvalidRequest { .. })
    ));
    let req = ask("claude-haiku-5-5").with_refusal_fallbacks(RefusalFallbacks::Default);
    assert!(matches!(
        encode(&strict(&req.model), &req),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, warnings) = encode(&lenient(&req.model), &req).unwrap();
    assert!(body.get("fallbacks").is_none());
    assert_eq!(warnings.len(), 1);
    assert_eq!(betas(&anthropic(), &req), None);
}

#[test]
fn a_fallback_response_names_the_served_model_and_bills_each_attempt() {
    // The documented response for Claude Fable 5 declining to Claude Opus 4.8.
    let body = json!({
        "id": "msg_01XFUDYJgAACzvnptvVoYEL", "type": "message", "role": "assistant",
        "model": "claude-opus-4-8",
        "content": [
            {"type": "fallback", "from": {"model": "claude-fable-5-2"},
             "to": {"model": "claude-opus-4-8"},
             "trigger": {"type": "refusal", "category": "cyber"}},
            {"type": "text", "text": "Hi! How can I help you today?"}
        ],
        "stop_reason": "end_turn", "stop_details": null,
        "usage": {
            "input_tokens": 412, "output_tokens": 264,
            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
            "iterations": [
                {"type": "message", "model": "claude-fable-5-2", "input_tokens": 535,
                 "output_tokens": 0, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0},
                {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 412,
                 "output_tokens": 264, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0}
            ]
        }
    });
    let resp = anthropic()
        .parse_response(body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.meta.resolved_model, "claude-opus-4-8");
    assert!(resp.meta.served_by_fallback);
    assert!(matches!(
        &resp.message.content[0],
        ContentBlock::Opaque { item, .. } if item["type"] == "fallback"
    ));
    let usage = &resp.usage;
    assert_eq!(
        usage.iterations[0].model.as_deref(),
        Some("claude-fable-5-2")
    );
    // The declined attempt at Fable's rates, the served one at Opus 4.8's.
    let fable = price_of("claude-fable-5-2").unwrap();
    assert_eq!(
        usage.estimate_cost_by_model(&fable, price_of),
        535 * 8 + 412 * 5 + 264 * 25
    );
}

#[test]
fn a_mid_stream_fallback_switches_the_served_model() {
    let fallback = json!({"type": "fallback", "from": {"model": "claude-fable-5-2"},
                          "to": {"model": "claude-opus-4-8"},
                          "trigger": {"type": "refusal", "category": null}});
    let events = decode(
        "claude-fable-5-2",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-fable-5-2",
                   "usage": {"input_tokens": 500, "output_tokens": 1}}}),
            json!({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": "Sure, "}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "content_block_start", "index": 1, "content_block": fallback}),
            json!({"type": "content_block_stop", "index": 1}),
            json!({"type": "content_block_start", "index": 2,
                   "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 2,
                   "delta": {"type": "text_delta", "text": "here it is."}}),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                   "usage": {"output_tokens": 30, "iterations": [
                       {"type": "message", "model": "claude-fable-5-2",
                        "input_tokens": 500, "output_tokens": 3},
                       {"type": "fallback_message", "model": "claude-opus-4-8",
                        "input_tokens": 505, "output_tokens": 30}]}}),
            json!({"type": "message_stop"}),
        ]),
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::OpaqueBlock { item, .. } if *item == fallback))
    );
    let Some(StreamEvent::MessageEnd { meta, usage, .. }) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(meta.resolved_model, "claude-opus-4-8");
    assert!(meta.served_by_fallback);
    assert_eq!(usage.iterations[1].kind, "fallback_message");

    // Without a fallback the stream is unchanged.
    let events = decode(
        "claude-fable-5-2",
        &sse(&[
            json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-fable-5-2",
                   "usage": {"input_tokens": 5}}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                   "usage": {"output_tokens": 1}}),
            json!({"type": "message_stop"}),
        ]),
    );
    let Some(StreamEvent::MessageEnd { meta, .. }) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(meta.resolved_model, "claude-fable-5-2");
    assert!(!meta.served_by_fallback);
    assert!(meta.applied_context_edits.is_empty());
}

#[test]
fn what_a_declined_model_left_before_a_fallback_is_not_sent_back() {
    let fallback = json!({"type": "fallback", "from": {"model": "claude-fable-5-2"},
                          "to": {"model": "claude-opus-4-8"},
                          "trigger": {"type": "refusal", "category": "cyber"}});
    let unanswered = json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                            "input": {"query": "q"}});
    let req = ChatRequest::new(
        "claude-fable-5-2",
        vec![
            Message::user("Q"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::opaque(
                        "anthropic",
                        json!({"type": "thinking",
                        "thinking": "", "signature": "c2ln"}),
                    ),
                    ContentBlock::text("Partial answer, "),
                    ContentBlock::opaque("anthropic", unanswered),
                    ContentBlock::ToolUse {
                        id: "toolu_1".into(),
                        name: "lookup".into(),
                        input: json!({}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                    ContentBlock::opaque("anthropic", fallback.clone()),
                    ContentBlock::text("The answer."),
                ],
            ),
            Message::tool_result("toolu_1", "stale"),
            Message::user("Thanks."),
        ],
    );
    let (body, warnings) = encode(&lenient(&req.model), &req).unwrap();
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            {"type": "text", "text": "Partial answer, "},
            fallback,
            {"type": "text", "text": "The answer."},
        ])
    );
    assert_eq!(
        body["messages"][2]["content"],
        json!([{"type": "text", "text": "Thanks."}])
    );
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("left out 4 block(s)"));
}

#[test]
fn token_counting_leaves_out_compaction_and_fallbacks() {
    let req = ask("claude-fable-5-2")
        .with_compaction(CompactionRequest::new())
        .with_refusal_fallbacks(RefusalFallbacks::Default);
    let count = connectllm_core::TokenCountRequest::from_chat(req);
    let (body, _) = anthropic()
        .build_count_tokens_body(&strict("claude-fable-5-2"), &count)
        .unwrap();
    assert!(body.get("compaction").is_none() && body.get("fallbacks").is_none());
}

#[test]
fn other_adapters_refuse_or_drop_context_features() {
    let edits = ask("us.anthropic.claude-opus-4-8-v1:0")
        .with_context_edit(ContextEdit::compact())
        .with_refusal_fallbacks(RefusalFallbacks::Default);
    assert!(matches!(
        bedrock().build_converse_body(&strict(&edits.model), &edits),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, _, warnings) = bedrock()
        .build_converse_body(&lenient(&edits.model), &edits)
        .unwrap();
    assert!(body.get("additionalModelRequestFields").is_none(), "{body}");
    assert_eq!(
        warnings
            .iter()
            .filter(|w| w.contains("context edit") || w.contains("refusal fallbacks"))
            .count(),
        2,
        "{warnings:?}"
    );

    let summary = ask("gpt-5.4").with_compaction(CompactionRequest::new());
    let chat = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            SecretString::from("k"),
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )),
    );
    assert!(matches!(
        chat.build_request_body(&lenient("gpt-5.4"), &summary, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
}

#[cfg(feature = "batch")]
#[test]
fn batches_drop_refusal_fallbacks() {
    use crate::batch::without_refusal_fallbacks;
    use connectllm_core::BatchItem;
    let items = vec![BatchItem {
        custom_id: "a".into(),
        request: ask("claude-fable-5-2").with_refusal_fallbacks(RefusalFallbacks::Default),
    }];
    assert!(matches!(
        without_refusal_fallbacks(&strict("claude-fable-5-2"), "anthropic", &items),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let kept =
        without_refusal_fallbacks(&lenient("claude-fable-5-2"), "anthropic", &items).unwrap();
    assert!(kept[0].request.refusal_fallbacks.is_none());
    assert_eq!(betas(&anthropic(), &kept[0].request), None);
}

#[test]
fn cumulative_usage_keeps_omitted_tools_and_replaces_repeated_counts() {
    use crate::protocols::merge_anthropic_usage;
    let mut raw = Value::Null;
    let start = json!({"input_tokens":2,"server_tool_use":{"web_search_requests":1}});
    merge_anthropic_usage(&mut raw, &start);
    let update = json!({"output_tokens":4,"server_tool_use":{"web_fetch_requests":2}});
    let usage = merge_anthropic_usage(&mut raw, &update);
    assert_eq!(usage.server_tool_calls["web_search"], 1);
    assert_eq!(usage.server_tool_calls["web_fetch"], 2);
    assert_eq!(merge_anthropic_usage(&mut raw, &update), usage);
    let end = json!({"server_tool_use":{"web_search_requests":0}});
    let usage = merge_anthropic_usage(&mut raw, &end);
    assert!(!usage.server_tool_calls.contains_key("web_search"));
    assert_eq!(usage.server_tool_calls["web_fetch"], 2);
}
