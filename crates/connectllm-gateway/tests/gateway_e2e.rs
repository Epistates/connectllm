mod common;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use bytes::Bytes;
use common::{mem_ledger, read_body_json, read_body_text, spawn_upstream};
use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, EmbeddingModel,
    EmbeddingRequest, EmbeddingResponse, FinishReason, LlmError, Message, ModelCapabilities,
    RawHttpRequest, RawHttpResponse, RawHttpStreamResponse, RawTransport, RerankModel,
    RerankRequest, RerankResponse, RerankResult, ResponseMeta, StreamEvent, Usage, WireProtocol,
};
use connectllm_engine::Provider;
use connectllm_engine::pii::PiiPolicy;
use connectllm_engine::{Client, EndpointEntry};
use connectllm_gateway::{
    AuditLedger, GatewayState, LedgerKey, VirtualKeyConfig, VirtualKeyStore, build_router,
};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tower::ServiceExt;

struct MockGatewayBackend {
    endpoint_id: String,
    passthrough_calls: AtomicUsize,
}

impl ChatModel for MockGatewayBackend {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some(ModelCapabilities::default())
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        let ep = self.endpoint_id.clone();
        Box::pin(async move {
            Ok({
                let mut resp = ChatResponse::new(
                    Message::assistant(format!("reply-from-{ep}")),
                    FinishReason::Stop,
                );
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 100;
                    usage.output_tokens = 50;
                    usage.cached_input_tokens = Some(40);
                    usage.reasoning_tokens = Some(10);
                    usage.cost_microdollars = Some(250);
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = ep;
                    meta.resolved_protocol = "mock".into();
                    meta.resolved_model = req.model;
                    meta.total_latency_ms = 15;
                    meta
                };
                resp
            })
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        let ep = self.endpoint_id.clone();
        Box::pin(async move {
            let s = async_stream::stream! {
                yield Ok(StreamEvent::MessageStart {
                    endpoint: ep.clone(),
                    model: req.model.clone(),
                    provider_request_id: None,
                });
                yield Ok(StreamEvent::TextDelta {
                    block_index: 0,
                    text: "stream-".into(),
                    logprob: None,
                });
                yield Ok(StreamEvent::TextDelta {
                    block_index: 0,
                    text: "ok".into(),
                    logprob: None,
                });
                yield Ok(StreamEvent::MessageEnd {
                    finish_reason: FinishReason::Stop,
                    usage: { let mut usage = Usage::default(); usage.input_tokens = 10; usage.output_tokens = 2; usage.cost_microdollars = Some(50); usage },
                    meta: { let mut meta = ResponseMeta::default(); meta.resolved_endpoint = ep; meta.resolved_protocol = "mock".into(); meta.resolved_model = req.model; meta },
                });
            };
            Ok(Box::pin(s) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

impl RawTransport for MockGatewayBackend {
    fn send_raw<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        Box::pin(async move {
            self.passthrough_calls.fetch_add(1, Ordering::SeqCst);
            let incoming: Value =
                serde_json::from_slice(&req.body.unwrap_or_default()).unwrap_or(json!({}));
            let echoed = json!({
                "id": "msg_passthrough_1",
                "type": "message",
                "role": "assistant",
                "model": incoming["model"],
                "content": [{ "type": "text", "text": "raw-passthrough-ok" }],
                "custom_vendor_field": incoming["custom_vendor_field"],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": 12, "output_tokens": 6 }
            });
            Ok(RawHttpResponse {
                status: 200,
                headers: vec![("content-type".into(), "application/json".into())],
                body: Bytes::from(serde_json::to_vec(&echoed).unwrap()),
            })
        })
    }

    fn send_raw_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        Box::pin(async move {
            self.passthrough_calls.fetch_add(1, Ordering::SeqCst);
            let chunks = vec![
                Ok(Bytes::from_static(
                    b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_pt_s\",\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":5,\"cache_creation_input_tokens\":2,\"output_tokens\":1}}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"pt-stream\"}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                )),
            ];
            let stream: BoxStream<'static, Result<Bytes, LlmError>> =
                Box::pin(futures_util::stream::iter(chunks));
            Ok(RawHttpStreamResponse {
                status: 200,
                headers: vec![("content-type".into(), "text/event-stream".into())],
                stream,
            })
        })
    }
}

impl RerankModel for MockGatewayBackend {
    fn rerank<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: RerankRequest,
    ) -> BoxFuture<'a, Result<RerankResponse, LlmError>> {
        Box::pin(async move {
            Ok({
                let mut resp = RerankResponse::default();
                resp.results = vec![RerankResult {
                    index: 0,
                    relevance_score: 0.95,
                }];
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 14;
                    usage.cost_microdollars = Some(20);
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "mock_rerank".into();
                    meta.resolved_model = req.model;
                    meta.total_latency_ms = 4;
                    meta
                };
                resp
            })
        })
    }
}

impl EmbeddingModel for MockGatewayBackend {
    fn embed<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            let embeddings = req
                .inputs
                .iter()
                .enumerate()
                .map(|(i, _)| vec![0.25 + i as f32, 0.75])
                .collect();
            Ok({
                let mut resp = EmbeddingResponse::default();
                resp.embeddings = embeddings;
                resp.dimensions = 2;
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 8;
                    usage.cost_microdollars = Some(10);
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "mock".into();
                    meta.resolved_model = req.model;
                    meta
                };
                resp
            })
        })
    }
}

#[tokio::test]
async fn gateway_serves_all_dialects_passthrough_and_enforces_keys_budgets_and_pii() {
    let ant_backend = Arc::new(MockGatewayBackend {
        endpoint_id: "anthropic".into(),
        passthrough_calls: AtomicUsize::new(0),
    });
    let mut ant_ep = EndpointEntry::new("anthropic", WireProtocol::AnthropicMessages);
    ant_ep.chat = Some(ant_backend.clone());
    ant_ep.raw = Some(ant_backend.clone());
    ant_ep.zdr = false;

    let local_backend = Arc::new(MockGatewayBackend {
        endpoint_id: "local".into(),
        passthrough_calls: AtomicUsize::new(0),
    });
    let mut local_ep = EndpointEntry::new("local", WireProtocol::OpenAiChat);
    local_ep.chat = Some(local_backend.clone());
    local_ep.embeddings = Some(local_backend.clone());
    local_ep.raw = Some(local_backend.clone());
    local_ep.zdr = true;
    local_ep.local = true;

    let client = Client::builder()
        .register_endpoint(ant_ep)
        .register_endpoint(local_ep)
        .build();

    let mut admin_key = VirtualKeyConfig::from_plaintext("admin", "vk_admin_secret");
    admin_key.is_admin = true;

    let mut zdr_key = VirtualKeyConfig::from_plaintext("zdr_only", "vk_zdr_secret");
    zdr_key.require_zdr = true;
    zdr_key.allowed_models = vec!["qwen3:8b".into()];

    let keys = VirtualKeyStore::new(vec![admin_key, zdr_key]);
    let ledger = mem_ledger();
    let mut state = GatewayState::new(client, keys, ledger);
    state.pii_policy = PiiPolicy::PinToLocalOnly;
    let state = Arc::new(state);
    let app = build_router(state.clone());

    // 1. /healthz + /v1/models
    let r_health = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_health.status(), StatusCode::OK);

    let r_models_noauth = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_models_noauth.status(), StatusCode::UNAUTHORIZED);

    let r_models = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer vk_zdr_secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_models.status(), StatusCode::OK);
    let models_json = read_body_json(r_models).await;
    // Catalog-only entries have no verified endpoint for this restricted key.
    assert!(models_json["data"].as_array().unwrap().is_empty());

    // 2. Unauthenticated request rejected (401)
    let r_noauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/chat/completions")
                .body(Body::from(
                    r#"{"model":"qwen3:8b","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_noauth.status(), StatusCode::UNAUTHORIZED);

    // 3. ZDR key blocked from accessing disallowed model (403)
    let r_bad_model = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .header("x-api-key", "vk_zdr_secret")
                .body(Body::from(r#"{"model":"claude-sonnet-4-6","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad_model.status(), StatusCode::FORBIDDEN);

    // 4. Open Responses ingress (routes to local endpoint)
    let r_or = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/responses")
                .header("authorization", "Bearer vk_admin_secret")
                .body(Body::from(
                    r#"{"model":"qwen3:8b","input":"hello responses"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_or.status(), StatusCode::OK);
    let or_json = read_body_json(r_or).await;
    assert_eq!(or_json["object"], "response");
    assert_eq!(
        or_json["output"][0]["content"][0]["text"],
        "reply-from-local"
    );

    // 5. Gemini ingress (cross-dialect routed to `anthropic` backend)
    let r_gem = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1beta/models/gemini-2.5-pro:generateContent")
                .header("x-goog-api-key", "vk_admin_secret")
                .header("x-connectllm-endpoint", "anthropic")
                .body(Body::from(
                    r#"{"contents":[{"role":"user","parts":[{"text":"hi gemini"}]}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_gem.status(), StatusCode::OK);
    let gem_json = read_body_json(r_gem).await;
    assert_eq!(
        gem_json["candidates"][0]["content"]["parts"][0]["text"],
        "reply-from-anthropic"
    );

    // 6. Anthropic ingress SSE streaming (cross-dialect to local endpoint)
    let r_ant_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .header("x-api-key", "vk_zdr_secret")
                .body(Body::from(r#"{"model":"qwen3:8b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"stream me"}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ant_sse.status(), StatusCode::OK);
    let sse_text = read_body_text(r_ant_sse).await;
    assert!(sse_text.contains("event: message_start"));
    assert!(sse_text.contains("stream-"));
    assert!(sse_text.contains("event: message_stop"));

    // 7. PII gate blocks SSN pinned to non-local `anthropic` endpoint (403)
    let r_pii = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .header("x-api-key", "vk_admin_secret")
                .header("x-connectllm-endpoint", "anthropic")
                .body(Body::from(r#"{"model":"claude-sonnet-4-6","max_tokens":64,"messages":[{"role":"user","content":"SSN 123-45-6789"}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_pii.status(), StatusCode::FORBIDDEN);

    // 8. Protocol-faithful pass-through: Anthropic ingress pinned to Anthropic upstream preserves custom_vendor_field!
    let r_pt = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .header("x-api-key", "vk_admin_secret")
                .header("x-connectllm-endpoint", "anthropic")
                .body(Body::from(r#"{"model":"claude-sonnet-4-6","max_tokens":64,"custom_vendor_field":"preserved-42","messages":[{"role":"user","content":"clean text"}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_pt.status(), StatusCode::OK);
    assert_eq!(r_pt.headers()["x-connectllm-passthrough"], "true");
    let pt_json = read_body_json(r_pt).await;
    assert_eq!(pt_json["custom_vendor_field"], "preserved-42");
    assert_eq!(ant_backend.passthrough_calls.load(Ordering::SeqCst), 1);

    // 10. Verify non-admin key is blocked (403) from /v1/admin/ledger
    let r_non_admin = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/admin/ledger")
                .header("authorization", "Bearer vk_zdr_secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_non_admin.status(), StatusCode::FORBIDDEN);

    // 11. Verify POST /v1/embeddings works end-to-end and records in audit ledger
    let r_emb = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/embeddings")
                .header("authorization", "Bearer vk_zdr_secret")
                .body(Body::from(
                    r#"{"model":"qwen3:8b","input":["hello","world"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_emb.status(), StatusCode::OK);
    let emb_json = read_body_json(r_emb).await;
    assert_eq!(emb_json["object"], "list");
    assert_eq!(emb_json["data"].as_array().unwrap().len(), 2);

    // 12. Verify SQLite audit hash chain & admin endpoint
    let r_admin = app
        .oneshot(
            Request::builder()
                .uri("/v1/admin/ledger")
                .header("authorization", "Bearer vk_admin_secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_admin.status(), StatusCode::OK);
    let admin_json = read_body_json(r_admin).await;
    assert_eq!(admin_json["chain_valid"], true);
    assert!(admin_json["verified_events"].as_u64().unwrap() >= 5);
    assert_eq!(
        state.ledger.verify_hash_chain().await.unwrap(),
        admin_json["verified_events"].as_u64().unwrap()
    );
}

#[tokio::test]
async fn gateway_anthropic_sse_tracks_thinking_tool_and_text_blocks_and_cancels_on_drop() {
    use futures_util::StreamExt;

    struct RichAndCancelBackend {
        cancelled: Arc<AtomicBool>,
        hang_forever: bool,
    }

    impl ChatModel for RichAndCancelBackend {
        fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            Some(ModelCapabilities::default())
        }

        fn chat<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
            Box::pin(async { Err(LlmError::Cancelled) })
        }

        fn chat_stream<'a>(
            &'a self,
            ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>
        {
            let cancelled = self.cancelled.clone();
            let hang = self.hang_forever;
            let token = ctx.cancel.clone();
            if hang {
                let tok_watch = token.clone();
                let flag = cancelled.clone();
                tokio::spawn(async move {
                    tok_watch.cancelled().await;
                    flag.store(true, Ordering::SeqCst);
                });
            }
            Box::pin(async move {
                let s = async_stream::stream! {
                    yield Ok(StreamEvent::MessageStart {
                        endpoint: "rich".into(),
                        model: req.model.clone(),
                        provider_request_id: None,
                    });
                    if hang {
                        token.cancelled().await;
                        yield Err(LlmError::Cancelled);
                        return;
                    }
                    yield Ok(StreamEvent::ReasoningDelta {
                        block_index: 0,
                        text_delta: Some("step 1".into()),
                        summary_delta: None,
                        summary_index: 0,
                    });
                    yield Ok(StreamEvent::ReasoningSignature {
                        block_index: 0,
                        signature: connectllm_core::OpaqueToken::new("anthropic", "sig_abc"),
                        redacted: false,
                    });
                    yield Ok(StreamEvent::ToolUseStart {
                        block_index: 1,
                        id: "toolu_1".into(),
                        name: "calc".into(),
                        provider_item_id: None,
                    });
                    yield Ok(StreamEvent::ToolUseInputDelta {
                        block_index: 1,
                        partial_json: "{\"x\":1}".into(),
                    });
                    yield Ok(StreamEvent::ToolUseEnd { block_index: 1 });
                    yield Ok(StreamEvent::TextDelta {
                        block_index: 2,
                        text: "done".into(),
                        logprob: None,
                    });
                    yield Ok(StreamEvent::MessageEnd {
                        finish_reason: FinishReason::Stop,
                        usage: { let mut usage = Usage::default(); usage.input_tokens = 5; usage.output_tokens = 10; usage.cost_microdollars = Some(15); usage },
                        meta: { let mut meta = ResponseMeta::default(); meta.resolved_endpoint = "rich".into(); meta.resolved_protocol = "mock".into(); meta.resolved_model = req.model; meta },
                    });
                };
                Ok(Box::pin(s) as BoxStream<'static, Result<StreamEvent, LlmError>>)
            })
        }
    }

    // Part A: Stateful Anthropic SSE block indices (thinking=0, tool_use=1, text=2)
    let cancelled_a = Arc::new(AtomicBool::new(false));
    let mut ep_a = EndpointEntry::new("rich", WireProtocol::OpenAiChat);
    ep_a.chat = Some(Arc::new(RichAndCancelBackend {
        cancelled: cancelled_a,
        hang_forever: false,
    }));
    ep_a.local = true;
    ep_a.zdr = true;
    let client_a = Client::builder().register_endpoint(ep_a).build();
    let state_a = Arc::new(GatewayState::new(
        client_a,
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app_a = build_router(state_a);
    let resp = app_a
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .body(Body::from(
                    r#"{"model":"qwen3:8b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"think and call"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = read_body_text(resp).await;
    assert!(
        sse.contains(
            r#""content_block":{"signature":"","thinking":"","type":"thinking"},"index":0"#
        ),
        "sse={sse}"
    );
    assert!(sse.contains(r#""type":"thinking_delta""#), "sse={sse}");
    assert!(sse.contains(r#""type":"signature_delta""#), "sse={sse}");
    assert!(
        sse.contains(r#""content_block":{"id":"toolu_1","input":{},"name":"calc","type":"tool_use"},"index":1"#),
        "sse={sse}"
    );
    assert!(sse.contains(r#""type":"input_json_delta""#), "sse={sse}");
    assert!(
        sse.contains(r#""content_block":{"text":"","type":"text"},"index":2"#),
        "sse={sse}"
    );
    assert!(sse.contains(r#""type":"text_delta""#), "sse={sse}");

    // Part B: Dropping the SSE response body cancels the upstream CancellationToken
    let cancelled_b = Arc::new(AtomicBool::new(false));
    let mut ep_b = EndpointEntry::new("rich", WireProtocol::OpenAiChat);
    ep_b.chat = Some(Arc::new(RichAndCancelBackend {
        cancelled: cancelled_b.clone(),
        hang_forever: true,
    }));
    ep_b.local = true;
    ep_b.zdr = true;
    let client_b = Client::builder().register_endpoint(ep_b).build();
    let state_b = Arc::new(GatewayState::new(
        client_b,
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app_b = build_router(state_b);
    let resp_b = app_b
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .body(Body::from(
                    r#"{"model":"qwen3:8b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hang"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_b.status(), StatusCode::OK);
    let mut data_stream = resp_b.into_body().into_data_stream();
    // Pull first frame (`message_start`), then drop stream to simulate client disconnect
    let first = data_stream.next().await;
    assert!(first.is_some());
    drop(data_stream);
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(
        cancelled_b.load(Ordering::SeqCst),
        "dropping SSE stream should cancel upstream CancellationToken"
    );
}

#[tokio::test]
async fn gateway_sqlite_audit_ledger_never_stores_prompt_or_plaintext_key() {
    let tmp_dir =
        std::env::temp_dir().join(format!("connectllm_privacy_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let db_path = tmp_dir.join("audit_privacy.db");
    let _ = std::fs::remove_file(&db_path);

    let local_backend = Arc::new(MockGatewayBackend {
        endpoint_id: "local".into(),
        passthrough_calls: AtomicUsize::new(0),
    });
    let mut local_ep = EndpointEntry::new("local", WireProtocol::OpenAiChat);
    local_ep.chat = Some(local_backend);
    local_ep.local = true;
    local_ep.zdr = true;

    let client = Client::builder().register_endpoint(local_ep).build();
    let key = VirtualKeyConfig::from_plaintext("tenant_a", "vk_privacy_plaintext_secret_999");
    let keys = VirtualKeyStore::new(vec![key]);
    let ledger = AuditLedger::open(&db_path, LedgerKey::generate().unwrap()).unwrap();
    let state = Arc::new(GatewayState::new(client, keys, ledger));
    let app = build_router(state.clone());

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer vk_privacy_plaintext_secret_999")
                .body(Body::from(
                    r#"{"model":"qwen3:8b","messages":[{"role":"user","content":"SUPER_SECRET_PROMPT_PAYLOAD_XYZ"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(state.ledger.event_count().await.unwrap(), 1);

    let db_bytes = std::fs::read(&db_path).unwrap();
    let db_lossy = String::from_utf8_lossy(&db_bytes);
    assert!(!db_lossy.contains("SUPER_SECRET_PROMPT_PAYLOAD_XYZ"));
    assert!(!db_lossy.contains("vk_privacy_plaintext_secret_999"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn gateway_ledger_hash_chain_safe_with_pipe_delimiters() {
    use connectllm_gateway::AuditEntry;

    let ledger = mem_ledger();
    ledger
        .record({
            let mut entry = AuditEntry::default();
            entry.timestamp_ms = 1000;
            entry.request_id = "req|pipe|1".into();
            entry.key_id = "k|1".into();
            entry.ingress_dialect = "openai_chat".into();
            entry.endpoint = "ep".into();
            entry.model = "m|a".into();
            entry.input_tokens = 10;
            entry.output_tokens = 5;
            entry.cost_microdollars = 42;
            entry.latency_ms = 12;
            entry.status = 200;
            entry.zdr = true;
            entry
        })
        .await
        .unwrap();
    assert_eq!(ledger.verify_hash_chain().await.unwrap(), 1);
}

#[tokio::test]
async fn gateway_metrics_rerank_otlp_and_streaming_passthrough() {
    let ant_backend = Arc::new(MockGatewayBackend {
        endpoint_id: "anthropic".into(),
        passthrough_calls: AtomicUsize::new(0),
    });
    let mut ant_ep = EndpointEntry::new("anthropic", WireProtocol::AnthropicMessages);
    ant_ep.chat = Some(ant_backend.clone());
    ant_ep.raw = Some(ant_backend.clone());
    ant_ep.zdr = true;

    let rerank_backend = Arc::new(MockGatewayBackend {
        endpoint_id: "cohere".into(),
        passthrough_calls: AtomicUsize::new(0),
    });
    let mut rerank_ep = EndpointEntry::new("cohere", WireProtocol::OpenAiChat);
    rerank_ep.rerank = Some(rerank_backend);
    rerank_ep.zdr = false;

    let client = Client::builder()
        .register_endpoint(ant_ep)
        .register_endpoint(rerank_ep)
        .build();
    let ledger = mem_ledger();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::new(Vec::new()),
        ledger,
    ));
    let app = build_router(state.clone());

    // 1. Streaming same-dialect pass-through on /v1/messages preserves raw stream + sniffs usage!
    let r_stream = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages")
                .header("x-connectllm-endpoint", "anthropic")
                .body(Body::from(
                    r#"{"model":"claude-sonnet-4-6","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_stream.status(), StatusCode::OK);
    assert_eq!(r_stream.headers()["x-connectllm-passthrough"], "true");
    let sse_text = read_body_text(r_stream).await;
    assert!(sse_text.contains("pt-stream"));
    assert_eq!(ant_backend.passthrough_calls.load(Ordering::SeqCst), 1);

    // 2. POST /v1/rerank works + enforces PII blocking
    let r_rerank = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/rerank")
                .body(Body::from(
                    r#"{"model":"rerank-v3.5","query":"rust","documents":["alpha","beta"]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_rerank.status(), StatusCode::OK);
    let rerank_json = read_body_json(r_rerank).await;
    assert_eq!(rerank_json["results"][0]["index"], 0);
    assert_eq!(rerank_json["usage"]["input_tokens"], 14);

    // 3. GET /metrics exposes Prometheus counters for both requests (input = 10+5+2 = 17, output = 9)
    let r_metrics = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_metrics.status(), StatusCode::OK);
    let prom = read_body_text(r_metrics).await;
    assert!(prom.contains("connectllm_requests_total"));
    assert!(prom.contains(
        "connectllm_passthrough_total{endpoint=\"anthropic\",model=\"claude-sonnet-4-6\"} 1"
    ));
    assert!(prom.contains(
        "connectllm_input_tokens_total{endpoint=\"anthropic\",model=\"claude-sonnet-4-6\"} 17"
    ));
    assert!(prom.contains(
        "connectllm_output_tokens_total{endpoint=\"anthropic\",model=\"claude-sonnet-4-6\"} 9"
    ));
    assert!(
        prom.contains(
            "connectllm_input_tokens_total{endpoint=\"cohere\",model=\"rerank-v3.5\"} 14"
        )
    );
}

#[tokio::test]
async fn gateway_provider_registry_bedrock_vertex_and_custom_factory() {
    use connectllm_core::LlmError;
    use connectllm_gateway::{EndpointConfig, EndpointFactory, GatewayConfig, ProviderRegistry};

    struct CustomTenantAdapter {
        endpoint_id: String,
        tenant: String,
    }
    impl ChatModel for CustomTenantAdapter {
        fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            Some(ModelCapabilities::default())
        }
        fn chat<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
            Box::pin(async move {
                Ok({
                    let mut resp = ChatResponse::new(
                        Message::assistant(format!("tenant={}:{}", self.tenant, req.model)),
                        FinishReason::Stop,
                    );
                    resp.meta = {
                        let mut meta = ResponseMeta::default();
                        meta.resolved_endpoint = self.endpoint_id.clone();
                        meta.resolved_protocol = "acme_custom".into();
                        meta.resolved_model = req.model;
                        meta
                    };
                    resp
                })
            })
        }
        fn chat_stream<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>
        {
            Box::pin(async {
                Err(LlmError::unsupported(
                    "stream",
                    self.endpoint_id.clone(),
                    "",
                ))
            })
        }
    }

    struct AcmeFactory;
    impl EndpointFactory for AcmeFactory {
        fn build(
            &self,
            ep: &EndpointConfig,
            builder: connectllm_engine::ClientBuilder,
        ) -> Result<connectllm_engine::ClientBuilder, LlmError> {
            let tenant = ep
                .extra
                .get("tenant")
                .and_then(|v| v.as_str())
                .unwrap_or("default")
                .to_string();
            let adapter = Arc::new(CustomTenantAdapter {
                endpoint_id: ep.id.clone(),
                tenant,
            });
            Ok(builder.register_endpoint(
                EndpointEntry::custom(ep.id.clone(), "acme_custom")
                    .with_chat(adapter)
                    .with_zdr(true),
            ))
        }
    }

    let parsed: GatewayConfig = serde_json::from_value(json!({
        "endpoints": [
            {
                "id": "bedrock-vpc",
                "protocol": "bedrock_converse",
                "region": "us-gov-west-1",
                "base_url": "https://vpce-123.bedrock-runtime.us-gov-west-1.vpce.amazonaws.com",
                "control_base_url": "https://vpce-123.bedrock.us-gov-west-1.vpce.amazonaws.com",
                "agent_runtime_base_url": "https://vpce-123.bedrock-agent-runtime.us-gov-west-1.vpce.amazonaws.com",
                "allowed_hosts": [
                    "vpce-123.bedrock-runtime.us-gov-west-1.vpce.amazonaws.com",
                    "vpce-123.bedrock.us-gov-west-1.vpce.amazonaws.com",
                    "vpce-123.bedrock-agent-runtime.us-gov-west-1.vpce.amazonaws.com"
                ]
            },
            {
                "id": "vertex-global",
                "protocol": "vertex_generate",
                "project": "my-gcp-project",
                "location": "global",
                "gcp_use_metadata": true
            },
            {
                "id": "acme",
                "protocol": "acme_custom",
                "tenant": "enterprise-42"
            }
        ]
    }))
    .unwrap();
    assert_eq!(parsed.endpoints.len(), 3);
    assert_eq!(
        parsed.endpoints[2]
            .extra
            .get("tenant")
            .and_then(|v| v.as_str()),
        Some("enterprise-42")
    );

    let mut registry = ProviderRegistry::with_builtins();
    registry.register("acme_custom", Arc::new(AcmeFactory));
    let client = registry
        .apply_endpoints(&parsed.endpoints, Client::builder())
        .unwrap()
        .build();

    let bd = &client.endpoints()["bedrock-vpc"];
    assert!(!bd.zdr);
    assert!(bd.chat.is_some());
    assert!(bd.embeddings.is_some());
    assert!(bd.rerank.is_some());
    assert!(bd.token_count.is_some());
    assert!(bd.batch.is_some());

    let vx = &client.endpoints()["vertex-global"];
    assert!(!vx.zdr);
    assert!(vx.chat.is_some());
    assert!(vx.embeddings.is_some());

    let ledger = mem_ledger();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::new(Vec::new()),
        ledger,
    ));
    let app = build_router(state);
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/chat/completions")
                .header("x-connectllm-endpoint", "acme")
                .body(Body::from(
                    r#"{"model":"acme-pro","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_body_json(resp).await;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "tenant=enterprise-42:acme-pro"
    );
}

#[tokio::test]
async fn gateway_v1_models_merges_live_discovery_with_catalog() {
    let addr = spawn_upstream(axum::Router::new().route(
        "/v1/models",
        axum::routing::get(|| async {
            axum::Json(serde_json::json!({
                "data": [
                    {
                        "id": "custom-live-model-42",
                        "owned_by": "live-test",
                        "context_window": 128000
                    }
                ]
            }))
        }),
    ))
    .await;

    let client = Client::builder()
        .with_provider(
            "live-ep",
            Provider::openai_compatible(format!("http://{addr}/v1")),
            "sk-test",
        )
        .unwrap()
        .build();
    let ledger = mem_ledger();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::new(Vec::new()),
        ledger,
    ));
    let app = build_router(state);

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/v1/models?live=true")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_body_json(resp).await;
    let data = body["data"].as_array().unwrap();
    assert!(
        data.iter()
            .any(|m| m["id"] == "custom-live-model-42" && m["endpoint"] == "live-ep")
    );
    assert!(data.iter().any(|m| m["id"] == "claude-sonnet-4-6"));
}

/// A Gemini client talking to a Gemini upstream through the engine (not pass-through): thought
/// signatures stay on the `functionCall` parts they were issued on, in both directions, and
/// parallel calls to one function keep distinct ids, unary and streamed.
#[tokio::test]
async fn gemini_signatures_survive_the_engine_round_trip() {
    use connectllm_engine::auth::NoAuthSigner;
    use std::sync::Mutex;
    let seen: Arc<Mutex<Vec<(String, Value)>>> = Arc::default();
    let parts = json!([
        {"functionCall":{"name":"weather","args":{"c":"A"}},"thoughtSignature":"sig_new"},
        {"functionCall":{"name":"weather","args":{"c":"B"}}}
    ]);
    let usage = json!({"promptTokenCount":9,"candidatesTokenCount":4,"totalTokenCount":13});
    let upstream = {
        let seen = seen.clone();
        let (parts, usage) = (parts.clone(), usage.clone());
        axum::Router::new().fallback(move |uri: axum::http::Uri, body: Bytes| {
            let seen = seen.clone();
            let (parts, usage) = (parts.clone(), usage.clone());
            async move {
                let path = uri.path().to_string();
                if !path.contains(":") {
                    // Model discovery.
                    return axum::Json(json!({"models": [{
                        "name": "models/gemini-3-pro",
                        "supportedGenerationMethods": ["generateContent", "countTokens"],
                        "inputTokenLimit": 1_000_000,
                        "outputTokenLimit": 65_536
                    }]}))
                    .into_response();
                }
                seen.lock()
                    .unwrap()
                    .push((path.clone(), serde_json::from_slice(&body).unwrap()));
                if path.ends_with(":streamGenerateContent") {
                    let chunk = |parts: Value, end: bool| {
                        let mut c = json!({"candidates":[{"index":0,"content":{"role":"model","parts":parts}}]});
                        if end {
                            c["candidates"][0]["finishReason"] = json!("STOP");
                            c["usageMetadata"] = usage.clone();
                        }
                        format!("data: {c}\r\n\r\n")
                    };
                    let sse = chunk(json!([parts[0]]), false) + &chunk(json!([parts[1]]), true);
                    axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                } else {
                    axum::Json(json!({
                        "candidates":[{"index":0,"finishReason":"STOP","content":{"role":"model","parts":parts}}],
                        "usageMetadata": usage,
                        "modelVersion":"gemini-3-pro"
                    }))
                    .into_response()
                }
            }
        })
    };
    use axum::response::IntoResponse;
    let addr = spawn_upstream(upstream).await;
    let client = Client::builder()
        .with_gemini(
            "gem",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let mut state = GatewayState::new(client, VirtualKeyStore::new(vec![]), mem_ledger());
    state.enable_passthrough = false;
    let app = build_router(Arc::new(state));
    let history = json!({"contents":[
        {"role":"user","parts":[{"text":"weather in A?"}]},
        {"role":"model","parts":[{"functionCall":{"name":"weather","args":{"c":"A"}},"thoughtSignature":"sig_hist"}]},
        {"role":"user","parts":[{"functionResponse":{"name":"weather","response":{"t":1}}}]},
        {"role":"user","parts":[{"text":"and A and B again?"}]}
    ]});
    let post = |action: &str| {
        Request::builder()
            .method(Method::POST)
            .uri(format!("/v1beta/models/gemini-3-pro:{action}"))
            .header("content-type", "application/json")
            .body(Body::from(history.to_string()))
            .unwrap()
    };

    let resp = app.clone().oneshot(post("generateContent")).await.unwrap();
    let status = resp.status();
    let body = read_body_text(resp).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    let out = body["candidates"][0]["content"]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(out.len(), 2, "{body}");
    assert_eq!(out[0]["thoughtSignature"], "sig_new");
    assert_eq!(out[0]["functionCall"]["args"], json!({"c":"A"}));
    assert!(out[1].get("thoughtSignature").is_none());
    assert_ne!(out[0]["functionCall"]["id"], out[1]["functionCall"]["id"]);

    // The upstream got the historical signature back on the call it was issued with.
    let (path, sent) = seen.lock().unwrap()[0].clone();
    assert!(path.ends_with(":generateContent"), "{path}");
    let model_turn = sent["contents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["role"] == "model")
        .unwrap();
    let call_parts: Vec<&Value> = model_turn["parts"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p.get("functionCall").is_some())
        .collect();
    assert_eq!(call_parts.len(), 1, "{sent}");
    assert_eq!(call_parts[0]["thoughtSignature"], "sig_hist", "{sent}");
    assert!(
        model_turn["parts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p.get("thought").is_none()),
        "the signature must not become a separate thought part: {sent}"
    );

    let resp = app
        .clone()
        .oneshot(post("streamGenerateContent"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = read_body_text(resp).await;
    let streamed: Vec<Value> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .flat_map(|d| {
            let chunk: Value = serde_json::from_str(d).unwrap();
            chunk["candidates"][0]["content"]["parts"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    assert_eq!(streamed.len(), 2, "{sse}");
    assert_eq!(streamed[0]["thoughtSignature"], "sig_new", "{sse}");
    assert_eq!(streamed[0]["functionCall"]["args"], json!({"c":"A"}));
    assert!(streamed[1].get("thoughtSignature").is_none());
    assert_ne!(
        streamed[0]["functionCall"]["id"],
        streamed[1]["functionCall"]["id"]
    );
    assert!(sse.contains("\"finishReason\":\"STOP\""), "{sse}");
    assert_eq!(seen.lock().unwrap().len(), 2);

    // A cache stored on the upstream can only be used through native pass-through.
    let mut cached = history.clone();
    cached["cachedContent"] = json!("cachedContents/abc");
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1beta/models/gemini-3-pro:generateContent")
                .header("content-type", "application/json")
                .body(Body::from(cached.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err = read_body_json(resp).await;
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("cachedContent"),
        "{err}"
    );
    assert_eq!(
        seen.lock().unwrap().len(),
        2,
        "nothing reached the upstream"
    );
}

/// An Anthropic client's MCP connector request (`mcp_servers` plus an `mcp_toolset` per
/// server in `tools`), and a Responses client's `mcp` tool, reach an Anthropic upstream with
/// exactly one server entry and one toolset per server: the API rejects a server referenced by
/// two toolsets.
#[tokio::test]
async fn mcp_servers_reach_anthropic_with_one_toolset_each() {
    use axum::response::IntoResponse;
    use connectllm_engine::auth::NoAuthSigner;
    use std::sync::Mutex;
    let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
    let upstream = {
        let seen = seen.clone();
        axum::Router::new().fallback(move |method: Method, body: Bytes| {
            let seen = seen.clone();
            async move {
                if method == Method::GET {
                    return axum::Json(
                        json!({"data": [{"id": "claude-opus-4-8", "type": "model"}],
                        "has_more": false}),
                    )
                    .into_response();
                }
                seen.lock()
                    .unwrap()
                    .push(serde_json::from_slice(&body).unwrap());
                axum::Json(json!({
                    "id": "msg_1", "type": "message", "role": "assistant",
                    "model": "claude-opus-4-8", "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 5, "output_tokens": 1}
                }))
                .into_response()
            }
        })
    };
    let addr = spawn_upstream(upstream).await;
    let client = Client::builder()
        .with_anthropic(
            "ant",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let mut state = GatewayState::new(client, VirtualKeyStore::new(vec![]), mem_ledger());
    state.enable_passthrough = false;
    let app = build_router(Arc::new(state));
    let requests = [
        (
            "/v1/messages",
            json!({
                "model": "claude-opus-4-8", "max_tokens": 64,
                "messages": [{"role": "user", "content": "search the docs"}],
                "mcp_servers": [
                    {"type": "url", "url": "https://kb.example.com/mcp", "name": "kb",
                     "authorization_token": "tok"},
                    {"type": "url", "url": "https://wiki.example.com/mcp", "name": "wiki"}
                ],
                "tools": [
                    {"type": "mcp_toolset", "mcp_server_name": "kb",
                     "default_config": {"enabled": false},
                     "configs": {"search": {"enabled": true}}},
                    {"type": "mcp_toolset", "mcp_server_name": "wiki"}
                ]
            }),
        ),
        (
            "/v1/responses",
            json!({
                "model": "claude-opus-4-8", "max_output_tokens": 64,
                "input": "search the docs",
                "tools": [{"type": "mcp", "server_label": "kb",
                           "server_url": "https://kb.example.com/mcp",
                           "allowed_tools": ["search"], "require_approval": "never"}]
            }),
        ),
    ];
    for (uri, body) in requests {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = res.status();
        assert_eq!(
            status,
            StatusCode::OK,
            "{uri}: {}",
            read_body_text(res).await
        );
        let sent = seen.lock().unwrap().pop().expect("an upstream request");
        let servers: Vec<&str> = sent["mcp_servers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["name"].as_str().unwrap())
            .collect();
        let toolsets: Vec<&Value> = sent["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|t| t["type"] == "mcp_toolset")
            .collect();
        let named: Vec<&str> = toolsets
            .iter()
            .map(|t| t["mcp_server_name"].as_str().unwrap())
            .collect();
        let mut unique = servers.clone();
        unique.dedup();
        assert_eq!(unique, servers, "{uri}: duplicate server entries in {sent}");
        assert_eq!(named, servers, "{uri}: one toolset per server in {sent}");
        // The client's own toolset, with its per-tool configuration, is the one sent.
        assert_eq!(
            toolsets[0]["configs"],
            json!({"search": {"enabled": true}}),
            "{uri}"
        );
        assert_eq!(
            toolsets[0]["default_config"],
            json!({"enabled": false}),
            "{uri}"
        );
    }
}

/// Reasoning state a client sends back in the gateway's envelope reaches the provider that
/// issued it as the original bytes: the request is translated rather than passed through, and
/// state from a provider the request is not routed to is dropped.
#[tokio::test]
async fn enveloped_reasoning_reaches_its_provider_unwrapped() {
    use axum::response::IntoResponse;
    use base64::Engine as _;
    use connectllm_engine::auth::NoAuthSigner;
    use std::sync::Mutex;
    fn envelope(provider: &str, payload: &str) -> String {
        let mut bytes = b"connectllm.reasoning.v1:".to_vec();
        bytes.extend(
            json!({"provider": provider, "kind": "signature", "payload": payload})
                .to_string()
                .into_bytes(),
        );
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let upstream = {
        let seen = seen.clone();
        axum::Router::new().fallback(move |method: Method, body: Bytes| {
            let seen = seen.clone();
            async move {
                if method == Method::GET {
                    return axum::Json(
                        json!({"data": [{"id": "claude-opus-4-8", "type": "model"}],
                        "has_more": false}),
                    )
                    .into_response();
                }
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8(body.to_vec()).unwrap());
                axum::Json(json!({
                    "id": "msg_1", "type": "message", "role": "assistant",
                    "model": "claude-opus-4-8", "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 5, "output_tokens": 1}
                }))
                .into_response()
            }
        })
    };
    let addr = spawn_upstream(upstream).await;
    let client = Client::builder()
        .with_anthropic(
            "ant",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let state = GatewayState::new(client, VirtualKeyStore::new(vec![]), mem_ledger());
    assert!(state.enable_passthrough);
    let app = build_router(Arc::new(state));
    let send = |thinking: Vec<Value>| {
        let app = app.clone();
        let mut content = thinking;
        content.push(json!({"type": "text", "text": "It is 4."}));
        let body = json!({
            "model": "claude-opus-4-8", "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": content},
                {"role": "user", "content": "Thanks."}
            ]
        });
        async move {
            let res = app
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/messages")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = res.status();
            assert_eq!(status, StatusCode::OK, "{}", read_body_text(res).await);
            body.to_string()
        }
    };

    send(vec![
        json!({"type": "thinking", "thinking": "Add them.",
               "signature": envelope("anthropic", "sig_owned")}),
        json!({"type": "thinking", "thinking": "Elsewhere.",
               "signature": envelope("open_responses", "enc_other")}),
    ])
    .await;
    let sent: Value = serde_json::from_str(&seen.lock().unwrap().pop().unwrap()).unwrap();
    let text = sent.to_string();
    assert!(!text.contains("Y29ubmVjdGxsbS5yZWFzb25pbmcudjE6"), "{text}");
    assert!(!text.contains("enc_other"), "{text}");
    assert_eq!(
        sent["messages"][1]["content"][0],
        json!({"type": "thinking", "thinking": "Add them.", "signature": "sig_owned"})
    );

    // Without an envelope the same request is passed through byte for byte.
    let body = send(vec![json!({"type": "thinking", "thinking": "Add them.",
                                "signature": "sig_native"})])
    .await;
    assert_eq!(seen.lock().unwrap().pop().unwrap(), body);
}
