//! Anthropic preserved thinking: the prefix-mismatch control and its beta, the response's
//! `input_transformations`, the capability flag, mid-conversation system messages, and that a
//! conversation replays exactly as the API returned it.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::catalog::Catalog;
use crate::client::Client;
use crate::protocols::anthropic::AnthropicStreamDecoder;
use crate::protocols::{AnthropicAdapter, BedrockConverseAdapter};
use connectllm_core::{
    CallContext, ChatModel, ChatRequest, ClearAt, ContentBlock, DegradationPolicy, FinishReason,
    InputTransformation, LlmError, Message, OpaqueToken, PrefixMismatchBehavior, ReasoningBlock,
    ReasoningConfig, ReasoningEffort, Role, SecretString, StreamAccumulator, StreamEvent,
    ToolChoice, TrustedHostPolicy,
};
use serde_json::{Value, json};
use std::sync::Arc;

const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";
const CLEAR_AT_BETA: &str = "mid-conversation-system-clear-at-2026-08-21";

fn signer() -> Arc<BearerAuthSigner> {
    Arc::new(BearerAuthSigner::new(
        SecretString::from("k"),
        TrustedHostPolicy::https_hosts(["api.anthropic.com"]),
    ))
}

fn anthropic() -> AnthropicAdapter {
    AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        signer(),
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

fn encode(ctx: &CallContext, req: &ChatRequest) -> Result<(Value, Vec<String>), LlmError> {
    anthropic()
        .build_request_body(ctx, req, false)
        .map(|(body, _, warnings)| (body, warnings))
}

fn betas(req: &ChatRequest) -> Vec<String> {
    anthropic()
        .request_headers(req)
        .into_iter()
        .find(|(name, _)| name == "anthropic-beta")
        .map(|(_, value)| value.split(',').map(str::to_string).collect())
        .unwrap_or_default()
}

fn binding(behavior: PrefixMismatchBehavior) -> ReasoningConfig {
    ReasoningConfig::default().with_prefix_mismatch_behavior(behavior)
}

fn ask_with(model: &str, reasoning: ReasoningConfig) -> ChatRequest {
    ChatRequest::new(model, vec![Message::user("Q")]).with_reasoning(reasoning)
}

fn decode(sse: &str) -> Vec<StreamEvent> {
    let mut dec = AnthropicStreamDecoder::new(
        "anthropic".into(),
        "claude-opus-5-5".into(),
        None,
        Vec::new(),
    );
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
fn prefix_mismatch_behavior_is_sent_in_thinking_with_its_beta() {
    for (behavior, wire) in [
        (PrefixMismatchBehavior::DropBlock, "drop_block"),
        (PrefixMismatchBehavior::Error, "error"),
    ] {
        let req = ask_with("claude-opus-5-5", binding(behavior));
        let (body, _) = encode(&strict(&req.model), &req).unwrap();
        // Opus 5.5 thinks by default, so the setting makes that explicit.
        assert_eq!(
            body["thinking"],
            json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": wire}})
        );
        assert!(betas(&req).contains(&BINDING_BETA.to_string()));
    }
    // With an effort the thinking carries both.
    let req = ask_with(
        "claude-fable-5-2",
        binding(PrefixMismatchBehavior::DropBlock).with_effort(ReasoningEffort::High),
    );
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(body["thinking"]["type"], "adaptive");
    assert_eq!(
        body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        "drop_block"
    );
    assert_eq!(body["output_config"]["effort"], "high");
}

#[test]
fn without_the_setting_there_is_no_binding_and_no_beta() {
    let req = ChatRequest::new("claude-opus-5-5", vec![Message::user("Q")])
        .with_reasoning(ReasoningConfig::default().with_effort(ReasoningEffort::Low));
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert!(body["thinking"].get("block_binding").is_none());
    assert!(!betas(&req).contains(&BINDING_BETA.to_string()));
}

#[test]
fn the_setting_with_thinking_off_is_refused_before_sending() {
    // Thinking turned off.
    let off = ReasoningConfig::default()
        .with_effort(ReasoningEffort::None)
        .with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock);
    let req = ask_with("claude-sonnet-5-5", off);
    let err = encode(&strict(&req.model), &req).unwrap_err();
    assert!(
        matches!(&err, LlmError::InvalidRequest { message, .. } if message.contains("needs thinking on")),
        "{err:?}"
    );
    // A model that takes only a thinking budget, and none given: thinking stays off.
    let req = ask_with(
        "claude-sonnet-4-5",
        binding(PrefixMismatchBehavior::DropBlock),
    );
    assert!(matches!(
        encode(&strict(&req.model), &req),
        Err(LlmError::InvalidRequest { .. })
    ));
    // The setting itself turns thinking on for a model that doesn't think unless asked.
    let req = ask_with(
        "claude-opus-4-7",
        binding(PrefixMismatchBehavior::DropBlock),
    );
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(body["thinking"]["type"], "adaptive");
    // A forced tool choice turns default thinking off.
    let mut req = ask_with("claude-opus-5", binding(PrefixMismatchBehavior::DropBlock));
    req.tool_choice = Some(ToolChoice::Required);
    req.tools.push(connectllm_core::ToolDefinition::new(
        "t",
        json!({"type": "object"}),
    ));
    assert!(matches!(
        encode(&lenient(&req.model), &req),
        Err(LlmError::InvalidRequest { .. })
    ));
    // The same request without the setting is fine.
    let mut plain = ChatRequest::new("claude-opus-4-7", vec![Message::user("Q")]);
    plain.reasoning = Some(ReasoningConfig::default().with_effort(ReasoningEffort::High));
    assert!(encode(&strict(&plain.model), &plain).is_ok());
}

#[test]
fn bedrock_converse_sends_the_binding_and_its_beta_in_the_body() {
    let req = ask_with(
        "us.anthropic.claude-opus-5-5-v1:0",
        binding(PrefixMismatchBehavior::DropBlock),
    );
    let (body, _, _) = bedrock()
        .build_converse_body(&strict(&req.model), &req)
        .unwrap();
    let fields = &body["additionalModelRequestFields"];
    assert_eq!(
        fields["thinking"],
        json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}})
    );
    assert_eq!(fields["anthropic_beta"], json!([BINDING_BETA]));

    let off = ReasoningConfig::default()
        .with_effort(ReasoningEffort::None)
        .with_prefix_mismatch_behavior(PrefixMismatchBehavior::Error);
    let req = ask_with("us.anthropic.claude-sonnet-5-5-v1:0", off);
    assert!(matches!(
        bedrock().build_converse_body(&strict(&req.model), &req),
        Err(LlmError::InvalidRequest { .. })
    ));
}

#[test]
fn input_transformations_are_parsed_from_a_unary_response() {
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "input_transformations": [
            {"type": "thinking_dropped", "path": "messages.1.content.0",
             "reason": "prefix_binding_mismatch"},
            {"type": "thinking_mismatch_allowed", "path": "messages.3.content.0",
             "reason": "prefix_binding_mismatch"},
            {"type": "thinking_dropped", "path": "messages.5.content.0",
             "reason": "model_binding_mismatch"},
            {"type": "something_new", "path": "messages.7", "detail": 1}
        ]
    });
    let resp = anthropic()
        .parse_response(body.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    let list = &resp.meta.input_transformations;
    assert_eq!(list.len(), 4);
    assert_eq!(
        list[0],
        InputTransformation::ThinkingDropped {
            path: "messages.1.content.0".into(),
            reason: "prefix_binding_mismatch".into()
        }
    );
    assert!(matches!(
        &list[1],
        InputTransformation::ThinkingMismatchAllowed { path, .. } if path == "messages.3.content.0"
    ));
    assert!(list[0].is_prefix_mismatch() && list[1].is_prefix_mismatch());
    assert!(!list[2].is_prefix_mismatch());
    // An unknown entry is kept as it came.
    assert_eq!(
        list[3],
        InputTransformation::Other(
            json!({"type": "something_new", "path": "messages.7", "detail": 1})
        )
    );
    assert_eq!(list[3].path(), Some("messages.7"));

    // No field, no entries.
    let plain = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [], "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    let resp = anthropic()
        .parse_response(plain.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert!(resp.meta.input_transformations.is_empty());
}

fn message_start(extra: Value) -> Value {
    let mut message = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [], "stop_reason": null,
        "usage": {"input_tokens": 3, "output_tokens": 0}
    });
    for (k, v) in extra.as_object().unwrap() {
        message[k] = v.clone();
    }
    json!({"type": "message_start", "message": message})
}

#[test]
fn input_transformations_arrive_on_the_stream_end_and_a_later_list_wins() {
    let dropped = json!({"type": "thinking_dropped", "path": "messages.1.content.0",
                         "reason": "prefix_binding_mismatch"});
    let events = decode(&sse(&[
        message_start(json!({"input_transformations": [dropped.clone()]})),
        json!({"type": "content_block_start", "index": 0,
               "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "text_delta", "text": "hi"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
               "usage": {"output_tokens": 1}}),
        json!({"type": "message_stop"}),
    ]));
    let Some(StreamEvent::MessageEnd { meta, .. }) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(
        meta.input_transformations,
        vec![InputTransformation::from_value(dropped)]
    );

    // After a mid-stream fallback the final `message_delta` carries the list that counts.
    let final_entry = json!({"type": "thinking_dropped", "path": "messages.1.content.0",
                             "reason": "model_binding_mismatch"});
    let events = decode(&sse(&[
        message_start(json!({"input_transformations": []})),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
               "usage": {"output_tokens": 1}, "input_transformations": [final_entry.clone()]}),
        json!({"type": "message_stop"}),
    ]));
    let Some(StreamEvent::MessageEnd { meta, .. }) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(
        meta.input_transformations,
        vec![InputTransformation::from_value(final_entry)]
    );
}

#[test]
fn preserved_thinking_capability_covers_the_documented_models_and_their_ids() {
    let adapter = anthropic();
    let flag = |model: &str| adapter.capabilities(model).unwrap().preserved_thinking;
    for model in [
        "claude-fable-5-2",
        "claude-mythos-5-2",
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        // Dated ids.
        "claude-opus-5-5-20260915",
        "claude-haiku-5-5-20260915",
    ] {
        assert!(flag(model), "{model}");
    }
    for model in [
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-haiku-4-5-20251001",
        "not-a-claude",
    ] {
        assert!(!flag(model), "{model}");
    }
    // Bedrock ids of the same models.
    let bedrock = bedrock();
    assert!(
        bedrock
            .capabilities("us.anthropic.claude-opus-5-5-v1:0")
            .unwrap()
            .preserved_thinking
    );
    assert!(
        !bedrock
            .capabilities("us.anthropic.claude-opus-4-7")
            .unwrap()
            .preserved_thinking
    );
}

#[test]
fn the_client_reports_preserved_thinking_for_aliases_and_the_catalog_agrees_with_the_rules() {
    let client = Client::builder()
        .with_anthropic("anthropic", "https://api.anthropic.com", signer())
        .unwrap()
        .build();
    for model in [
        "claude-fable",
        "claude-fable-5-2",
        "claude-haiku-5",
        "claude-opus-5-5-20260915",
    ] {
        assert!(
            client
                .capabilities("anthropic", model)
                .unwrap()
                .preserved_thinking,
            "{model}"
        );
    }
    assert!(
        !client
            .capabilities("anthropic", "claude-opus-5")
            .unwrap()
            .preserved_thinking
    );
    // Every catalog entry of an Anthropic model says what the adapter's rules say.
    let adapter = anthropic();
    for entry in Catalog::builtin().all_models() {
        if entry.id.starts_with("claude-") {
            assert_eq!(
                entry.capabilities.preserved_thinking,
                adapter.capabilities(&entry.id).unwrap().preserved_thinking,
                "{}",
                entry.id
            );
        }
    }
}

fn signed(text: &str, sig: &str) -> ContentBlock {
    let mut block = ReasoningBlock::default();
    block.text = Some(text.into());
    block.signature = Some(OpaqueToken::new("anthropic", sig));
    ContentBlock::Reasoning(block)
}

fn redacted(data: &str) -> ContentBlock {
    let mut block = ReasoningBlock::default();
    block.signature = Some(OpaqueToken::new("anthropic", data));
    block.redacted = true;
    ContentBlock::Reasoning(block)
}

/// The assistant turn the tests replay, in the order the API returned it.
fn assistant_wire() -> Value {
    json!([
        {"type": "thinking", "thinking": "", "signature": "sig-empty"},
        {"type": "redacted_thinking", "data": "red-1"},
        {"type": "thinking", "thinking": "plan", "signature": "sig-plan"},
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "toolu_1", "name": "t", "input": {"a": 1}},
        {"type": "thinking", "thinking": "", "signature": "sig-late"},
        {"type": "text", "text": "Done."}
    ])
}

fn replay(content: Vec<ContentBlock>) -> Value {
    let req = ChatRequest::new(
        "claude-opus-5-5",
        vec![
            Message::user("Q"),
            Message::new(Role::Assistant, content),
            Message::tool_result("toolu_1", "ok"),
        ],
    );
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    body["messages"][1]["content"].clone()
}

#[test]
fn a_unary_response_replays_with_empty_thinking_and_its_order_intact() {
    let response = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": assistant_wire(), "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    let resp = anthropic()
        .parse_response(response.to_string().as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(replay(resp.message.content), assistant_wire());
}

#[test]
fn a_streamed_response_replays_with_empty_thinking_and_its_order_intact() {
    let block = |index: usize, content_block: Value, deltas: Vec<Value>| {
        let mut out = vec![json!({"type": "content_block_start", "index": index,
                                   "content_block": content_block})];
        for delta in deltas {
            out.push(json!({"type": "content_block_delta", "index": index, "delta": delta}));
        }
        out.push(json!({"type": "content_block_stop", "index": index}));
        out
    };
    let mut frames = vec![message_start(json!({}))];
    // Thinking with no text at all (`display: "omitted"`): only the signature arrives.
    frames.extend(block(
        0,
        json!({"type": "thinking", "thinking": "", "signature": ""}),
        vec![json!({"type": "signature_delta", "signature": "sig-empty"})],
    ));
    frames.extend(block(
        1,
        json!({"type": "redacted_thinking", "data": "red-1"}),
        vec![],
    ));
    frames.extend(block(
        2,
        json!({"type": "thinking", "thinking": "", "signature": ""}),
        vec![
            json!({"type": "thinking_delta", "thinking": "pl"}),
            json!({"type": "thinking_delta", "thinking": "an"}),
            json!({"type": "signature_delta", "signature": "sig-plan"}),
        ],
    ));
    frames.extend(block(
        3,
        json!({"type": "text", "text": ""}),
        vec![json!({"type": "text_delta", "text": "Checking."})],
    ));
    frames.extend(block(
        4,
        json!({"type": "tool_use", "id": "toolu_1", "name": "t", "input": {}}),
        vec![json!({"type": "input_json_delta", "partial_json": "{\"a\": 1}"})],
    ));
    frames.extend(block(
        5,
        json!({"type": "thinking", "thinking": "", "signature": ""}),
        vec![json!({"type": "signature_delta", "signature": "sig-late"})],
    ));
    frames.extend(block(
        6,
        json!({"type": "text", "text": ""}),
        vec![json!({"type": "text_delta", "text": "Done."})],
    ));
    frames.push(
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                       "usage": {"output_tokens": 9}}),
    );
    frames.push(json!({"type": "message_stop"}));
    let mut acc = StreamAccumulator::new();
    for event in decode(&sse(&frames)) {
        acc.push(&event);
    }
    let resp = acc.try_finish().unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(replay(resp.message.content), assistant_wire());
}

#[test]
fn replay_keeps_signed_blocks_and_drops_only_other_providers_state() {
    let content = vec![
        signed("", "s1"),
        redacted("r1"),
        // Another provider's reasoning has no place in an Anthropic request.
        {
            let mut other = ReasoningBlock::default();
            other.signature = Some(OpaqueToken::new("gemini", "g"));
            ContentBlock::Reasoning(other)
        },
        signed("x", "s2"),
        ContentBlock::text("t"),
    ];
    assert_eq!(
        replay(content),
        json!([
            {"type": "thinking", "thinking": "", "signature": "s1"},
            {"type": "redacted_thinking", "data": "r1"},
            {"type": "thinking", "thinking": "x", "signature": "s2"},
            {"type": "text", "text": "t"}
        ])
    );
}

fn convo(model: &str, middle: Message) -> ChatRequest {
    let mut req = ChatRequest::new(
        model,
        vec![
            Message::system("base"),
            Message::user("one"),
            Message::new(
                Role::Assistant,
                vec![signed("", "s1"), ContentBlock::text("a")],
            ),
            Message::user("two"),
            middle,
        ],
    );
    req.max_output_tokens = Some(100);
    req
}

#[test]
fn a_mid_conversation_system_message_stays_in_place_and_leaves_system_alone() {
    let req = convo(
        "claude-opus-5-5",
        Message::system_in_place("Plan mode is off."),
    );
    let (body, warnings) = encode(&strict(&req.model), &req).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    // Only the ordinary system message is in `system`.
    assert_eq!(body["system"], json!([{"type": "text", "text": "base"}]));
    let roles: Vec<&str> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["user", "assistant", "user", "system"]);
    assert_eq!(
        body["messages"][3],
        json!({"role": "system", "content": [{"type": "text", "text": "Plan mode is off."}]})
    );
    // `never` is the default, which needs neither the field nor the beta.
    assert!(betas(&req).is_empty());
}

#[test]
fn a_turn_scoped_system_message_carries_clear_at_and_its_beta() {
    let req = convo(
        "claude-sonnet-5-5",
        Message::system_reminder("Under 50 words."),
    );
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(
        body["messages"][3],
        json!({"role": "system", "clear_at": "next_user_message",
               "content": [{"type": "text", "text": "Under 50 words."}]})
    );
    assert_eq!(betas(&req), [CLEAR_AT_BETA]);

    // It takes no cache breakpoint.
    let cached = Message::new(
        Role::System,
        vec![ContentBlock::text_cached(
            "Reminder",
            connectllm_core::CacheControl::ephemeral_5m(),
        )],
    )
    .with_clear_at(ClearAt::NextUserMessage);
    let req = convo("claude-sonnet-5-5", cached);
    let (body, warnings) = encode(&strict(&req.model), &req).unwrap();
    assert!(
        body["messages"][3]["content"][0]
            .get("cache_control")
            .is_none()
    );
    assert!(warnings.iter().any(|w| w.contains("cache breakpoint")));
}

#[test]
fn consecutive_mid_conversation_system_messages_are_not_merged() {
    let mut req = convo("claude-fable-5-2", Message::system_in_place("one"));
    req.messages.push(Message::system_reminder("two"));
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 5);
    assert_eq!(messages[3]["content"][0]["text"], "one");
    assert_eq!(messages[4]["content"][0]["text"], "two");
}

#[test]
fn models_that_reject_system_messages_leave_them_out_or_fail() {
    for model in ["claude-sonnet-5", "claude-opus-4-7", "claude-haiku-5"] {
        let req = convo(model, Message::system_in_place("Hello"));
        let err = encode(&strict(model), &req).unwrap_err();
        assert!(
            matches!(err, LlmError::UnsupportedCapability { .. }),
            "{model}: {err:?}"
        );
        let (body, warnings) = encode(&lenient(model), &req).unwrap();
        assert_eq!(body["messages"].as_array().unwrap().len(), 3, "{model}");
        // The text is sent in place, in the last user message, not left out.
        let last = body["messages"][2]["content"].as_array().unwrap();
        assert_eq!(last.last().unwrap()["text"], "Hello", "{model}");
        assert!(
            warnings.iter().any(|w| w.contains("mid-conversation")),
            "{model}: {warnings:?}"
        );
    }
    // A model the table can't read is the provider's call, so the message is sent.
    let req = convo("my-claude-proxy", Message::system_in_place("Hello"));
    let (body, _) = encode(&strict("my-claude-proxy"), &req).unwrap();
    assert_eq!(body["messages"][3]["role"], "system");
}

#[test]
fn an_ordinary_system_message_is_still_hoisted_wherever_it_sits() {
    let req = convo("claude-opus-5-5", Message::system("late"));
    let (body, _) = encode(&strict(&req.model), &req).unwrap();
    assert_eq!(
        body["system"],
        json!([{"type": "text", "text": "base"}, {"type": "text", "text": "late"}])
    );
    assert_eq!(body["messages"].as_array().unwrap().len(), 3);
}

#[test]
fn mid_conversation_system_capability_follows_the_rules_the_catalog_and_the_protocol() {
    let adapter = anthropic();
    let flag = |model: &str| adapter.capabilities(model).unwrap().mid_conversation_system;
    for model in [
        "claude-fable-5",
        "claude-fable-5-2",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-5-5-20260915",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ] {
        assert!(flag(model), "{model}");
    }
    for model in [
        "claude-sonnet-5",
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
        "not-a-claude",
    ] {
        assert!(!flag(model), "{model}");
    }
    // Converse takes no system message in place, whatever the model.
    assert!(
        !bedrock()
            .capabilities("us.anthropic.claude-opus-5-5-v1:0")
            .unwrap()
            .mid_conversation_system
    );
    // The client resolves aliases, and the catalog says what the rules say.
    let client = Client::builder()
        .with_anthropic("anthropic", "https://api.anthropic.com", signer())
        .unwrap()
        .build();
    for model in ["claude-fable", "claude-haiku-5"] {
        assert!(
            client
                .capabilities("anthropic", model)
                .unwrap()
                .mid_conversation_system,
            "{model}"
        );
    }
    for entry in Catalog::builtin().all_models() {
        if entry.id.starts_with("claude-") {
            assert_eq!(
                entry.capabilities.mid_conversation_system,
                flag(&entry.id),
                "{}",
                entry.id
            );
        }
    }
}
