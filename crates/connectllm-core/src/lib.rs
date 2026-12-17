//! Zero-HTTP core data model, error taxonomy, capabilities, and object-safe traits for ConnectLLM.
//!
//! `connectllm-core` intentionally excludes all HTTP clients, TLS stacks, databases, and async
//! runtimes so any application, orchestrator, or downstream adapter can depend on it with
//! minimal compile cost.
//!
//! # Key Contracts
//!
//! - **Lossless IR** (`ChatRequest`, `ChatResponse`, `ContentBlock`, `ReasoningBlock`):
//!   round-trips thinking text, redacted/opaque reasoning signatures (`OpaqueToken`), multimodal
//!   media sources, tool call graphs, cache breakpoints (`CacheControl`), and `ResponseFormat::JsonSchema`.
//! - **Total-Input-Semantics `Usage`**: standardizes `input_tokens = uncached + cached_input_tokens + cache_write_tokens`
//!   alongside fixed-point microdollar cost calculation (`u64` / `u128`, `$1 = 1_000_000`).
//! - **Scheduler-Aware Error Taxonomy** (`LlmError`, `ErrorDisposition`): distinguishes
//!   retryable backoff, auth refresh, local saturation failover, dead-letter row faults, and cancellation.
//! - **Security Boundaries**: `SecretString` (redacted `Debug`/`Display` + `ZeroizeOnDrop`),
//!   `TrustedHostPolicy` (loopback-only plaintext HTTP, pinned metadata/IMDS, SSRF/userinfo rejection),
//!   and `AuthSigner`.
//! - **Modular Object-Safe Traits**: `ChatModel`, `EmbeddingModel`, `BatchModel`, `RerankModel`,
//!   `ModelLifecycle`, `RawTransport`, and `BlobStager`.
//!
//! Every public item is at the crate root, and that is its only path: the source files are
//! private modules.

#![forbid(unsafe_code)]

mod attempt;
mod auth;
mod capability;
mod context;
mod error;
mod ir;
mod ratelimit;
mod request;
mod response;
mod secret;
mod stream;
mod traits;

pub use attempt::*;
pub use auth::*;
pub use capability::*;
pub use context::*;
pub use error::*;
pub use ir::*;
pub use ratelimit::*;
pub use request::*;
pub use response::*;
pub use secret::*;
pub use stream::*;
pub use traits::*;

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use std::time::Duration;

    #[test]
    fn secret_string_redacts_debug() {
        let s = SecretString::from("sk-super-secret-value");
        assert_eq!(format!("{s:?}"), "SecretString([REDACTED])");
        assert_eq!(s.expose_secret(), "sk-super-secret-value");
    }

    #[test]
    fn context_management_and_fallbacks_round_trip_through_json() {
        let req = ChatRequest::new("claude-opus-5-5", vec![Message::user("hi")])
            .with_context_edit(ContextEdit::clear_thinking(ThinkingKeep::Turns(2)))
            .with_context_edit(ContextEdit::ClearToolUses {
                trigger: Some(ContextTrigger::ToolUses(10)),
                keep_tool_uses: Some(3),
                clear_at_least_input_tokens: None,
                exclude_tools: vec!["web_search".into()],
                clear_tool_inputs: true,
            })
            .with_context_edit(ContextEdit::compact())
            .with_compaction(CompactionRequest::new().with_instructions("keep names"))
            .with_refusal_fallbacks(RefusalFallbacks::Models(vec![FallbackModel::new(
                "claude-opus-4-8",
            )]));
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(
            json["context_edits"],
            serde_json::json!([
                {"type": "clear_thinking", "keep": {"turns": 2}},
                {"type": "clear_tool_uses", "trigger": {"type": "tool_uses", "value": 10},
                 "keep_tool_uses": 3, "exclude_tools": ["web_search"], "clear_tool_inputs": true},
                {"type": "compact"},
            ])
        );
        assert_eq!(json["compaction"]["instructions"], "keep names");
        assert_eq!(
            json["refusal_fallbacks"],
            serde_json::json!({"models": [{"model": "claude-opus-4-8"}]})
        );
        assert_eq!(serde_json::from_value::<ChatRequest>(json).unwrap(), req);
        assert_eq!(
            serde_json::to_value(RefusalFallbacks::Default).unwrap(),
            serde_json::json!("default")
        );
        // Requests serialized before these fields existed still parse, and new requests
        // without them serialize as before.
        let plain = ChatRequest::new("m", vec![Message::user("hi")]);
        let json = serde_json::to_value(&plain).unwrap();
        assert!(json.get("context_edits").is_none() && json.get("refusal_fallbacks").is_none());
        assert_eq!(serde_json::from_value::<ChatRequest>(json).unwrap(), plain);
    }

    #[test]
    fn preserved_thinking_types_round_trip_through_json() {
        let config = ReasoningConfig::default()
            .with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock);
        let json = serde_json::to_value(&config).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"prefix_mismatch_behavior": "drop_block"})
        );
        assert_eq!(
            serde_json::from_value::<ReasoningConfig>(json).unwrap(),
            config
        );
        // Configs saved before the setting existed still parse.
        let old = serde_json::from_value::<ReasoningConfig>(serde_json::json!({"effort": "low"}));
        assert_eq!(old.unwrap().prefix_mismatch_behavior, None);

        let msg = Message::system_reminder("short");
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(json["clear_at"], "next_user_message");
        assert_eq!(serde_json::from_value::<Message>(json).unwrap(), msg);
        assert!(
            serde_json::to_value(Message::system("x"))
                .unwrap()
                .get("clear_at")
                .is_none()
        );
        assert_eq!(Message::system_in_place("x").clear_at, Some(ClearAt::Never));

        let entries = serde_json::json!([
            {"type": "thinking_dropped", "path": "messages.1.content.0",
             "reason": "prefix_binding_mismatch"},
            {"type": "thinking_mismatch_allowed", "path": "messages.3.content.0",
             "reason": "prefix_binding_mismatch"},
            {"type": "a_newer_type", "path": "messages.5", "extra": [1]},
            {"type": "thinking_dropped"}
        ]);
        let parsed: Vec<InputTransformation> = serde_json::from_value(entries.clone()).unwrap();
        assert!(matches!(
            parsed[0],
            InputTransformation::ThinkingDropped { .. }
        ));
        assert!(matches!(
            parsed[1],
            InputTransformation::ThinkingMismatchAllowed { .. }
        ));
        // A type this version doesn't know, or an entry with no path, stays as it came.
        assert!(matches!(parsed[2], InputTransformation::Other(_)));
        assert!(matches!(parsed[3], InputTransformation::Other(_)));
        assert_eq!(serde_json::to_value(&parsed).unwrap(), entries);

        // Tool changes and deferred tools round-trip, and older JSON still reads.
        let change = Message::system_tool_changes(vec![
            ContentBlock::add_tool(ToolDefinition::new("a", serde_json::json!({}))),
            ContentBlock::offer_tool("b"),
            ContentBlock::remove_tool("c"),
        ]);
        let json = serde_json::to_value(&change).unwrap();
        assert_eq!(json["content"][1]["type"], "tool_addition");
        assert_eq!(serde_json::from_value::<Message>(json).unwrap(), change);
        let tool: ToolDefinition = serde_json::from_value(
            serde_json::json!({"name": "t", "parameters": {}, "strict": false}),
        )
        .unwrap();
        assert!(!tool.defer_loading);
        assert!(
            serde_json::to_value(&tool)
                .unwrap()
                .get("defer_loading")
                .is_none()
        );
        let wire =
            serde_json::json!({"type": "mcp_tool_reference", "server_name": "s", "name": "n"});
        assert_eq!(ToolReference::from_wire(&wire).unwrap().to_wire(), wire);
        assert_eq!(
            ToolReference::from_wire(&serde_json::json!({"type": "x"})),
            None
        );

        // Capabilities serialized before the flag existed still parse, with it off.
        let mut old = serde_json::to_value(ModelCapabilities::default()).unwrap();
        old.as_object_mut()
            .unwrap()
            .remove("preserved_thinking")
            .unwrap();
        let caps: ModelCapabilities = serde_json::from_value(old).unwrap();
        assert!(!caps.preserved_thinking);
        assert!(
            ModelCapabilities::default()
                .with_preserved_thinking(true)
                .preserved_thinking
        );
    }

    #[test]
    fn reasoning_effort_wire_names_match_serde() {
        for effort in [
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::XHigh,
            ReasoningEffort::Max,
        ] {
            assert_eq!(
                serde_json::to_value(effort).unwrap(),
                serde_json::json!(effort.as_str())
            );
            assert_eq!(effort.as_str().to_uppercase().parse(), Ok(effort));
        }
        assert!("ultra".parse::<ReasoningEffort>().is_err());
    }

    #[test]
    fn host_policy_for_base_url() {
        assert_eq!(
            TrustedHostPolicy::for_base_url("http://127.0.0.1:11434").unwrap(),
            TrustedHostPolicy::https_hosts(["127.0.0.1:11434"])
        );
        assert_eq!(
            TrustedHostPolicy::for_base_url("https://API.example.com/v1").unwrap(),
            TrustedHostPolicy::https_hosts(["api.example.com:443"])
        );
        assert_eq!(
            TrustedHostPolicy::for_base_url("https://proxy.internal:8443/v1").unwrap(),
            TrustedHostPolicy::https_hosts(["proxy.internal:8443"])
        );
        assert!(TrustedHostPolicy::for_base_url("api.example.com").is_err());
        assert!(TrustedHostPolicy::for_base_url("").is_err());
    }

    #[test]
    fn error_disposition_serializes_as_a_kind_tagged_object() {
        let cases = [
            (
                ErrorDisposition::RetryAfter(Some(Duration::from_millis(1500))),
                serde_json::json!({"kind": "retry_after", "after_ms": 1500}),
            ),
            (
                ErrorDisposition::RetryAfter(None),
                serde_json::json!({"kind": "retry_after"}),
            ),
            (
                ErrorDisposition::RefreshAuthAndRetry,
                serde_json::json!({"kind": "refresh_auth_and_retry"}),
            ),
            (
                ErrorDisposition::FailoverAllowed,
                serde_json::json!({"kind": "failover_allowed"}),
            ),
            (
                ErrorDisposition::DeadLetterRow,
                serde_json::json!({"kind": "dead_letter_row"}),
            ),
            (
                ErrorDisposition::HaltPipeline,
                serde_json::json!({"kind": "halt_pipeline"}),
            ),
            (
                ErrorDisposition::Cancelled,
                serde_json::json!({"kind": "cancelled"}),
            ),
        ];
        for (disposition, json) in cases {
            assert_eq!(serde_json::to_value(disposition).unwrap(), json);
            assert_eq!(
                serde_json::from_value::<ErrorDisposition>(json).unwrap(),
                disposition
            );
        }

        let row = BatchRowOutcome::failure("r1", "too long", ErrorDisposition::DeadLetterRow);
        let line = serde_json::to_string(&row).unwrap();
        assert_eq!(
            line,
            r#"{"custom_id":"r1","result":{"Err":"too long"},"error_disposition":{"kind":"dead_letter_row"}}"#
        );
        let back: BatchRowOutcome = serde_json::from_str(&line).unwrap();
        assert_eq!(
            back.error_disposition,
            Some(ErrorDisposition::DeadLetterRow)
        );
    }

    #[test]
    fn error_dispositions_match_scheduler_contract() {
        let rl = LlmError::RateLimited {
            message: "slow down".into(),
            retry_after: Some(Duration::from_secs(3)),
            provenance: Default::default(),
        };
        assert_eq!(
            rl.disposition(),
            ErrorDisposition::RetryAfter(Some(Duration::from_secs(3)))
        );

        let auth = LlmError::auth_expired("expired");
        assert_eq!(auth.disposition(), ErrorDisposition::RefreshAuthAndRetry);

        let local = LlmError::LocalResourceExhausted {
            kind: LocalResourceKind::VramOom,
            message: "oom".into(),
            provenance: Default::default(),
        };
        assert_eq!(local.disposition(), ErrorDisposition::FailoverAllowed);

        let ovf = LlmError::ContextOverflow {
            message: "too long".into(),
            limit: Some(8192),
            requested: Some(9000),
            provenance: Default::default(),
        };
        assert_eq!(ovf.disposition(), ErrorDisposition::DeadLetterRow);

        let quota = LlmError::QuotaExceeded {
            message: "cap hit".into(),
            provenance: Default::default(),
        };
        assert_eq!(quota.disposition(), ErrorDisposition::HaltPipeline);
        assert_eq!(
            LlmError::Cancelled.disposition(),
            ErrorDisposition::Cancelled
        );
    }

    #[test]
    fn trusted_host_policy_blocks_ssrf_vectors() {
        let policy = TrustedHostPolicy::https_hosts(["api.openai.com", "*.googleapis.com"]);
        assert!(
            policy
                .validate_url("https://api.openai.com/v1/responses")
                .is_ok()
        );
        assert!(
            policy
                .validate_url("https://generativelanguage.googleapis.com/v1beta/models")
                .is_ok()
        );

        // Reject userinfo trick, plaintext non-local http, unallowed hosts, and control chars.
        assert!(
            policy
                .validate_url("https://api.openai.com@evil.com/v1/responses")
                .is_err()
        );
        assert!(
            policy
                .validate_url("http://api.openai.com/v1/responses")
                .is_err()
        );
        assert!(
            policy
                .validate_url("https://evil.com/v1/responses")
                .is_err()
        );
        assert!(
            policy
                .validate_url("https://api.openai.com/v1/responses\r\n")
                .is_err()
        );

        let local = TrustedHostPolicy::localhost_only();
        assert!(
            local
                .validate_url("http://127.0.0.1:11434/api/tags")
                .is_ok()
        );
        assert!(
            local
                .validate_url("http://localhost:1234/api/v1/models")
                .is_ok()
        );
        assert!(
            local
                .validate_url("http://169.254.169.254/latest/meta-data")
                .is_err()
        );
    }

    #[test]
    fn usage_fixed_point_cost_math() {
        let pricing = ModelPricing {
            input_micros_per_1m: 3_000_000,          // $3.00 / 1M
            output_micros_per_1m: 15_000_000,        // $15.00 / 1M
            cache_read_micros_per_1m: Some(300_000), // $0.30 / 1M
            cache_write_5m_micros_per_1m: Some(3_750_000),
            cache_write_1h_micros_per_1m: Some(6_000_000),
            ..Default::default()
        };
        let usage = Usage {
            // Total input semantics: 500k uncached + 500k cached read + 100k cache write
            input_tokens: 1_100_000,
            output_tokens: 100_000,
            cached_input_tokens: Some(500_000),
            cache_write_tokens: Some(100_000),
            cache_write_5m_tokens: Some(100_000),
            ..Default::default()
        };
        // Uncached input: 0.5M * $3.00 = $1.50 (1_500_000)
        // Cache read:     0.5M * $0.30 = $0.15 (150_000)
        // Cache write 5m: 0.1M * $3.75 = $0.375 (375_000)
        // Output:         0.1M * $15.0 = $1.50 (1_500_000)
        // Total = $3.525 = 3_525_000 microdollars
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 3_525_000);
    }

    #[test]
    fn stream_accumulator_reconstructs_reasoning_text_and_tools() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::MessageStart {
            endpoint: "anthropic".into(),
            model: "claude-sonnet-4-6".into(),
            provider_request_id: Some("req_123".into()),
        });
        acc.push(&StreamEvent::ReasoningDelta {
            block_index: 0,
            text_delta: Some("Step 1. ".into()),
            summary_delta: None,
            summary_index: 0,
        });
        acc.push(&StreamEvent::ReasoningSignature {
            block_index: 0,
            signature: OpaqueToken::new("anthropic", "sig_abc"),
            redacted: false,
        });
        acc.push(&StreamEvent::TextDelta {
            block_index: 1,
            text: "Hello ".into(),
            logprob: None,
        });
        acc.push(&StreamEvent::TextDelta {
            block_index: 1,
            text: "world".into(),
            logprob: None,
        });
        acc.push(&StreamEvent::ToolUseStart {
            block_index: 2,
            id: "call_1".into(),
            name: "lookup".into(),
            provider_item_id: None,
        });
        acc.push(&StreamEvent::ToolUseInputDelta {
            block_index: 2,
            partial_json: "{\"q\":\"rust\"}".into(),
        });
        acc.push(&StreamEvent::ToolUseEnd { block_index: 2 });
        acc.push(&StreamEvent::MessageEnd {
            finish_reason: FinishReason::ToolCalls,
            usage: Usage {
                input_tokens: 10,
                output_tokens: 20,
                ..Default::default()
            },
            meta: ResponseMeta {
                resolved_endpoint: "anthropic".into(),
                resolved_protocol: "anthropic_messages".into(),
                resolved_model: "claude-sonnet-4-6".into(),
                provider_request_id: Some("req_123".into()),
                total_latency_ms: 42,
                attempt_count: 1,
                ..Default::default()
            },
        });

        let resp = acc.finish();
        assert_eq!(resp.text(), "Hello world");
        assert_eq!(resp.reasoning_text().as_deref(), Some("Step 1. "));
        assert_eq!(
            resp.reasoning_blocks()[0]
                .signature
                .as_ref()
                .map(|s| s.value.as_str()),
            Some("sig_abc")
        );
        let tools = resp.tool_uses();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].1, "lookup");
        assert_eq!(tools[0].2["q"], "rust");
        assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn media_source_bytes_roundtrips_base64() {
        let src = MediaSource::Bytes {
            mime_type: "image/png".into(),
            data: Bytes::from_static(b"\x89PNG\r\n"),
        };
        let json = serde_json::to_string(&src).unwrap();
        let decoded: MediaSource = serde_json::from_str(&json).unwrap();
        assert_eq!(src, decoded);
    }

    #[test]
    fn reasoning_summary_serializes_as_parts_and_reads_the_old_string() {
        let block = ReasoningBlock {
            summary: vec!["One.".into(), "Two.".into()],
            ..Default::default()
        };
        let json = serde_json::to_value(&block).unwrap();
        assert_eq!(json["summary"], serde_json::json!(["One.", "Two."]));
        let back: ReasoningBlock = serde_json::from_value(json).unwrap();
        assert_eq!(back, block);
        assert_eq!(back.summary_text().as_deref(), Some("One.\n\nTwo."));

        // Before 0.2 the summary was one string, or absent.
        let old: ReasoningBlock =
            serde_json::from_str(r#"{"summary":"One.\nTwo.","redacted":false}"#).unwrap();
        assert_eq!(old.summary, ["One.\nTwo."]);
        for absent in [r#"{"summary":null}"#, "{}"] {
            let old: ReasoningBlock = serde_json::from_str(absent).unwrap();
            assert!(old.summary.is_empty(), "{absent}");
            assert_eq!(old.summary_text(), None);
        }
        let empty = serde_json::to_value(ReasoningBlock::default()).unwrap();
        assert!(empty.get("summary").is_none());
    }

    #[test]
    fn stream_accumulator_keeps_summary_parts_apart() {
        let mut acc = StreamAccumulator::new();
        for (summary_index, delta) in [(0, "A"), (0, "b"), (1, ""), (1, "C"), (2, ""), (1, "d")] {
            acc.push(&StreamEvent::ReasoningDelta {
                block_index: 0,
                text_delta: None,
                summary_delta: Some(delta.into()),
                summary_index,
            });
        }
        let resp = acc.finish();
        assert_eq!(resp.reasoning_blocks()[0].summary, ["Ab", "Cd", ""]);

        // An event without the index reads as part 0.
        let ev: StreamEvent = serde_json::from_str(
            r#"{"event":"reasoning_delta","block_index":0,"summary_delta":"x"}"#,
        )
        .unwrap();
        assert!(matches!(
            ev,
            StreamEvent::ReasoningDelta {
                summary_index: 0,
                ..
            }
        ));
    }

    #[test]
    fn stream_accumulator_appends_chunked_reasoning_signature() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ReasoningDelta {
            block_index: 0,
            text_delta: Some("thinking".into()),
            summary_delta: None,
            summary_index: 0,
        });
        acc.push(&StreamEvent::ReasoningSignature {
            block_index: 0,
            signature: OpaqueToken::new("anthropic", "part1_"),
            redacted: false,
        });
        acc.push(&StreamEvent::ReasoningSignature {
            block_index: 0,
            signature: OpaqueToken::new("anthropic", "part2"),
            redacted: false,
        });
        let resp = acc.finish();
        assert_eq!(
            resp.reasoning_blocks()[0]
                .signature
                .as_ref()
                .map(|s| s.value.as_str()),
            Some("part1_part2")
        );
    }

    #[test]
    fn stream_accumulator_opens_new_block_on_kind_conflict() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ReasoningDelta {
            block_index: 0,
            text_delta: Some("think".into()),
            summary_delta: None,
            summary_index: 0,
        });
        // An adapter that reuses index 0 for the answer text must not lose it.
        acc.push(&StreamEvent::TextDelta {
            block_index: 0,
            text: "answer".into(),
            logprob: None,
        });
        let resp = acc.finish();
        assert_eq!(resp.reasoning_text().as_deref(), Some("think"));
        assert_eq!(resp.text(), "answer");
        assert_eq!(resp.message.content.len(), 2);
    }

    #[test]
    fn stream_accumulator_buffers_tool_deltas_before_start() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ToolUseInputDelta {
            block_index: 1,
            partial_json: "{\"q\":".into(),
        });
        acc.push(&StreamEvent::ToolUseStart {
            block_index: 1,
            id: "call_1".into(),
            name: "lookup".into(),
            provider_item_id: None,
        });
        acc.push(&StreamEvent::ToolUseInputDelta {
            block_index: 1,
            partial_json: "\"rust\"}".into(),
        });
        let resp = acc.try_finish().unwrap();
        let tools = resp.tool_uses();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].2["q"], "rust");
    }

    #[test]
    fn stream_accumulator_keeps_unparseable_tool_json_and_try_finish_rejects_it() {
        let events = [
            StreamEvent::ToolUseStart {
                block_index: 0,
                id: "call_9".into(),
                name: "search".into(),
                provider_item_id: None,
            },
            StreamEvent::ToolUseInputDelta {
                block_index: 0,
                partial_json: "{\"q\": \"trunc".into(),
            },
        ];
        let mut acc = StreamAccumulator::new();
        for ev in &events {
            acc.push(ev);
        }
        let resp = acc.finish();
        assert_eq!(
            resp.tool_uses()[0].2,
            &serde_json::Value::String("{\"q\": \"trunc".into())
        );

        let mut acc = StreamAccumulator::new();
        for ev in &events {
            acc.push(ev);
        }
        let err = acc.try_finish().unwrap_err();
        assert!(
            matches!(&err, LlmError::InvalidRequest { message, .. } if message.contains("call_9")),
            "{err:?}"
        );
    }

    #[test]
    fn trusted_host_policy_supports_port_pinning_and_rejects_empty_wildcard() {
        let port_policy = TrustedHostPolicy::https_hosts(["localhost:11434", "api.openai.com:443"]);
        assert!(
            port_policy
                .validate_url("http://localhost:11434/api/tags")
                .is_ok()
        );
        assert!(
            port_policy
                .validate_url("http://localhost:9999/api/tags")
                .is_err()
        );
        assert!(
            port_policy
                .validate_url("https://api.openai.com/v1/responses")
                .is_ok()
        );
        assert!(
            port_policy
                .validate_url("https://api.openai.com:8443/v1/responses")
                .is_err()
        );

        let bad_wild = TrustedHostPolicy::https_hosts(["*."]);
        assert!(bad_wild.validate_url("https://evil.com/v1").is_err());
    }

    #[test]
    fn trusted_host_policy_aws_imds_only_pins_strictly() {
        let imds = TrustedHostPolicy::aws_imds_only();
        assert!(
            imds.validate_url("http://169.254.169.254/latest/api/token")
                .is_ok()
        );
        assert!(imds.validate_url("http://localhost/latest").is_err());
        assert!(imds.validate_url("http://evil.internal/latest").is_err());

        let normal = TrustedHostPolicy::https_hosts(["api.openai.com"]);
        assert!(
            normal
                .validate_url("http://169.254.169.254/latest/api/token")
                .is_err()
        );
    }

    #[test]
    fn mcp_server_config_redacts_secrets_in_debug() {
        let cfg = McpServerConfig::new("huggingface", "https://huggingface.co/mcp")
            .with_allowed_tools(["model_search"])
            .with_header("x-custom-secret", "super-secret-header-val")
            .with_authorization_token("hf_secret_token_987");
        let dbg = format!("{cfg:?}");
        assert!(dbg.contains("huggingface"));
        assert!(dbg.contains("x-custom-secret"));
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("super-secret-header-val"));
        assert!(!dbg.contains("hf_secret_token_987"));
    }

    #[test]
    fn misplaced_system_messages_name_where_the_api_would_answer_400() {
        let at = |messages: Vec<Message>| -> Vec<usize> {
            ChatRequest::new("m", messages)
                .misplaced_system_messages()
                .into_iter()
                .map(|m| m.index)
                .collect()
        };
        // After a user turn, ending the conversation or before an assistant turn: fine.
        assert!(at(vec![Message::user("a"), Message::system_in_place("s")]).is_empty());
        assert!(
            at(vec![
                Message::user("a"),
                Message::system_in_place("s"),
                Message::system_reminder("t"),
                Message::assistant("b"),
            ])
            .is_empty()
        );
        // Ordinary system messages join the system prompt and are not part of the sequence.
        assert!(
            at(vec![
                Message::system("top"),
                Message::user("a"),
                Message::system("also top"),
                Message::system_in_place("s"),
            ])
            .is_empty()
        );
        // Right after an assistant turn.
        assert_eq!(
            at(vec![
                Message::user("a"),
                Message::assistant("b"),
                Message::system_in_place("s"),
            ]),
            [2]
        );
        // First, or right before a user message; a run is reported whole.
        assert_eq!(
            at(vec![Message::system_in_place("s"), Message::user("a")]),
            [0]
        );
        assert_eq!(
            at(vec![
                Message::user("a"),
                Message::system_in_place("s"),
                Message::system_reminder("t"),
                Message::user("b"),
            ]),
            [1, 2]
        );
        // After an assistant turn that ends in a server tool result.
        let server_result = Message::new(
            Role::Assistant,
            vec![ContentBlock::Opaque {
                provider: "anthropic".into(),
                item: serde_json::json!({"type": "web_search_tool_result"}),
            }],
        );
        assert!(
            at(vec![
                Message::user("a"),
                server_result,
                Message::system_in_place("s")
            ])
            .is_empty()
        );
    }
}
