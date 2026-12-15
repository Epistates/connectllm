use connectllm_core::LocalResourceKind;
use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, FinishReason,
    LlmError, LocalModelInstance, Message, ModelCapabilities, ResponseMeta, SmartStrategy,
    StreamEvent, Usage, WireProtocol,
};
use connectllm_engine::catalog::{
    Catalog, generate_ed25519_keypair_pkcs8, sign_catalog, verify_catalog,
};
use connectllm_engine::ewma::{EwmaTracker, parse_virtual_route};
use connectllm_engine::{Client, EndpointEntry};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[test]
fn signed_catalog_verifies_and_detects_tampering() {
    let (pkcs8, pub_bytes) = generate_ed25519_keypair_pkcs8().unwrap();
    let mut catalog = Catalog::builtin();
    assert!(catalog.resolve("smart-general").is_some());
    assert_eq!(
        catalog
            .resolve("claude-sonnet-4-6")
            .unwrap()
            .pricing
            .as_ref()
            .unwrap()
            .input_micros_per_1m,
        3_000_000
    );

    // Overlay live local instances without clobbering curated pricing.
    catalog.overlay_live_models(
        "ollama",
        &[
            {
                let mut instance = LocalModelInstance::default();
                instance.id = "qwen3:8b".into();
                instance.loaded = true;
                instance.quantization = Some("Q4_K_M".into());
                instance.active_context_window = Some(65_536);
                instance.vram_used_bytes = Some(5_000_000_000);
                instance.queue_depth = Some(0);
                instance
            },
            {
                let mut instance = LocalModelInstance::default();
                instance.id = "deepseek-r1:14b".into();
                instance.quantization = Some("Q4_K_M".into());
                instance.active_context_window = Some(32_768);
                instance
            },
        ],
    );
    assert_eq!(
        catalog
            .resolve("qwen3:8b")
            .unwrap()
            .capabilities
            .context_window,
        65_536
    );
    assert!(catalog.resolve("deepseek-r1:14b").is_some());

    let snap = catalog.to_snapshot("2026-12-01T18:00:00Z");
    let mut env = sign_catalog(&snap, &pkcs8, "key-1").unwrap();
    let verified = verify_catalog(&env, &pub_bytes).unwrap();
    assert_eq!(verified.models.len(), snap.models.len());

    // Tamper with payload -> verification must fail!
    env.payload_json = env.payload_json.replace("3000000", "1");
    let err = verify_catalog(&env, &pub_bytes).unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }));
}

#[test]
fn virtual_route_parser_handles_openrouter_style_routes() {
    let r1 = parse_virtual_route("route:fastest").unwrap();
    assert_eq!(r1.strategy, SmartStrategy::Fastest);
    assert_eq!(r1.base_model, None);

    let r2 = parse_virtual_route("gpt-5.4-mini:nitro").unwrap();
    assert_eq!(r2.strategy, SmartStrategy::Fastest);
    assert_eq!(r2.base_model.as_deref(), Some("gpt-5.4-mini"));

    let r3 = parse_virtual_route("claude-sonnet-4-6:floor").unwrap();
    assert_eq!(r3.strategy, SmartStrategy::Cheapest);
    assert_eq!(r3.base_model.as_deref(), Some("claude-sonnet-4-6"));

    let r4 = parse_virtual_route("qwen3:local").unwrap();
    assert!(r4.require_local);
    assert_eq!(r4.base_model.as_deref(), Some("qwen3"));

    let r5 = parse_virtual_route("claude-sonnet-4-6:zdr").unwrap();
    assert!(r5.require_zdr);
    assert_eq!(r5.base_model.as_deref(), Some("claude-sonnet-4-6"));

    assert!(parse_virtual_route("gpt-5.4-mini").is_none());
}

struct TaggedEndpointChat {
    endpoint_id: String,
}

impl ChatModel for TaggedEndpointChat {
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
                    Message::assistant(format!("{ep}:{}", req.model)),
                    FinishReason::Stop,
                );
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 1_000;
                    usage.output_tokens = 500;
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = ep;
                    meta.resolved_protocol = "mock".into();
                    meta.resolved_model = req.model;
                    meta.total_latency_ms = 40;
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
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn ewma_fastest_and_catalog_cheapest_routing() {
    let ewma = Arc::new(EwmaTracker::new(0.5));
    // Slow endpoint A, fast endpoint B
    ewma.record_success("ep_a", "gpt-5.4-mini", Some(800), 50, 2000, 0, 100)
        .await;
    ewma.record_success("ep_b", "gpt-5.4-mini", Some(40), 100, 200, 50, 100)
        .await;

    let mut e1 = EndpointEntry::new("ep_a", WireProtocol::OpenAiChat);
    e1.chat = Some(Arc::new(TaggedEndpointChat {
        endpoint_id: "ep_a".into(),
    }));
    let mut e2 = EndpointEntry::new("ep_b", WireProtocol::OpenAiChat);
    e2.chat = Some(Arc::new(TaggedEndpointChat {
        endpoint_id: "ep_b".into(),
    }));

    let client = Client::builder()
        .register_endpoint(e1)
        .register_endpoint(e2)
        .with_ewma_tracker(ewma)
        .build();

    // `:nitro` resolves via EWMA to faster endpoint `ep_b` and populates cost from builtin catalog!
    let ctx = CallContext::smart(SmartStrategy::LocalFirst);
    let r_fast = client
        .chat(
            &ctx,
            ChatRequest::new("gpt-5.4-mini:nitro", vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    assert_eq!(r_fast.meta.resolved_endpoint, "ep_b");
    assert_eq!(r_fast.meta.resolved_model, "gpt-5.4-mini");
    // 1000 input at $0.75/M plus 500 output at $4.50/M = 3000 microdollars.
    assert_eq!(r_fast.usage.cost_microdollars, Some(3000));

    // Cheapest strategy compares fallback_chain models using catalog pricing (`gemini-2.5-flash` vs `claude-opus-4-7`).
    let cheap_ctx = CallContext::smart(SmartStrategy::Cheapest).with_fallback_chain(vec![
        ("ep_a".into(), "claude-opus-4-7".into()),
        ("ep_b".into(), "gemini-2.5-flash".into()),
    ]);
    let r_cheap = client
        .chat(
            &cheap_ctx,
            ChatRequest::new("ignored", vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    assert_eq!(r_cheap.meta.resolved_model, "gemini-2.5-flash");
}

#[tokio::test]
async fn streaming_records_ewma_and_populates_catalog_cost() {
    use connectllm_core::{BoxStream, StreamEvent};
    use futures_util::StreamExt;

    struct StreamingMockChat {
        endpoint_id: String,
    }

    impl ChatModel for StreamingMockChat {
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
            _ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>
        {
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
                        text: "hello".into(),
                        logprob: None,
                    });
                    yield Ok(StreamEvent::MessageEnd {
                        finish_reason: FinishReason::Stop,
                        usage: { let mut usage = Usage::default(); usage.input_tokens = 1_000; usage.output_tokens = 500; usage },
                        meta: { let mut meta = ResponseMeta::default(); meta.resolved_endpoint = ep; meta.resolved_protocol = "mock".into(); meta.resolved_model = req.model; meta.ttft_ms = Some(40); meta.total_latency_ms = 200; meta },
                    });
                };
                Ok(Box::pin(s) as BoxStream<'static, Result<StreamEvent, LlmError>>)
            })
        }
    }

    let mut ep = EndpointEntry::new("ep_stream", WireProtocol::OpenAiChat);
    ep.chat = Some(Arc::new(StreamingMockChat {
        endpoint_id: "ep_stream".into(),
    }));
    let client = Client::builder().register_endpoint(ep).build();
    let ctx = CallContext::pinned("ep_stream", "gpt-5.4-mini");
    let mut stream = client
        .chat_stream(
            &ctx,
            ChatRequest::new("gpt-5.4-mini", vec![Message::user("hi")]),
        )
        .await
        .unwrap();

    let mut end_cost = None;
    while let Some(ev) = stream.next().await {
        if let StreamEvent::MessageEnd { usage, .. } = ev.unwrap() {
            end_cost = usage.cost_microdollars;
        }
    }
    // 1000 input at $0.75/M plus 500 output at $4.50/M = 3000 microdollars.
    assert_eq!(end_cost, Some(3000));
    let snap = client
        .ewma()
        .metrics("ep_stream", "gpt-5.4-mini")
        .await
        .expect("EWMA sample should be recorded on streaming completion");
    assert_eq!(snap.samples, 1);
}

#[tokio::test]
async fn catalog_models_dev_importer_and_ewma_disk_persistence() {
    use connectllm_engine::catalog::parse_models_dev_catalog;
    use std::time::{SystemTime, UNIX_EPOCH};

    let builtin = Catalog::builtin();
    assert!(builtin.all_models().len() >= 14);
    assert!(builtin.resolve("o3").is_some());
    assert!(builtin.resolve("deepseek-v3").is_some());
    assert!(builtin.resolve("grok-3").is_some());
    assert!(builtin.resolve("rerank-v3.5").is_some());

    let raw_models_dev = br#"{
        "openrouter": {
            "id": "openrouter",
            "name": "OpenRouter",
            "models": {
                "qwen3-coder-480b": {
                    "id": "qwen3-coder-480b",
                    "tool_call": true,
                    "reasoning": true,
                    "modalities": { "input": ["text", "image"] },
                    "cost": { "input": 1.25, "output": 5.0, "cache_read": 0.25 },
                    "limit": { "context": 262144, "output": 32768 }
                }
            }
        }
    }"#;
    let imported = parse_models_dev_catalog(raw_models_dev, "2026-12-03").unwrap();
    let mut merged = Catalog::builtin();
    merged.merge_snapshot(imported);
    let m = merged.resolve("openrouter/qwen3-coder-480b").unwrap();
    assert_eq!(m.id, "qwen3-coder-480b");
    let pricing = m.pricing.as_ref().unwrap();
    assert_eq!(pricing.input_micros_per_1m, 1_250_000);
    assert_eq!(pricing.output_micros_per_1m, 5_000_000);
    assert_eq!(pricing.cache_read_micros_per_1m, Some(250_000));
    assert_eq!(m.capabilities.context_window, 262_144);

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("connectllm_ewma_{nonce}.json"));
    let tracker1 = EwmaTracker::new(0.5);
    assert!(!tracker1.load_from_path(&path).await.unwrap());
    tracker1
        .record_success("ep_fast", "gpt-5.4-mini", Some(35), 200, 1000, 50, 100)
        .await;
    tracker1.save_to_path(&path).await.unwrap();

    let tracker2 = EwmaTracker::default();
    assert!(tracker2.load_from_path(&path).await.unwrap());
    let loaded = tracker2.metrics("ep_fast", "gpt-5.4-mini").await.unwrap();
    assert_eq!(loaded.samples, 1);
    assert!((loaded.ewma_ttft_ms - 35.0).abs() < 1e-6);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn q4_2026_catalog_flagships_resolve() {
    let catalog = Catalog::builtin();
    for id in [
        "claude-fable-5-2",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ] {
        assert!(catalog.resolve(id).is_some(), "missing catalog entry {id}");
    }
    assert_eq!(
        catalog.resolve("gemini-4-argon").unwrap().id,
        "gemini-4-carbon"
    );
}

#[test]
fn models_dev_conflicting_prices_require_a_qualified_provider() {
    use connectllm_engine::catalog::parse_models_dev_catalog;
    let raw = br#"{
        "provider-a": { "models": {
            "shared-model": { "id": "shared-model", "limit": { "context": 1000, "output": 100 } },
            "free-model": { "id": "free-model", "cost": { "input": 0, "output": 0 } }
        } },
        "provider-b": { "models": {
            "shared-model": { "id": "shared-model", "cost": { "input": 2.0, "output": 8.0 } }
        } }
    }"#;
    let snap = parse_models_dev_catalog(raw, "2026-12-08").unwrap();
    let shared = &snap.models["shared-model"];
    assert!(shared.pricing.is_none());
    assert!(snap.models["provider-a/shared-model"].pricing.is_none());
    assert_eq!(
        snap.models["provider-b/shared-model"]
            .pricing
            .as_ref()
            .unwrap()
            .input_micros_per_1m,
        2_000_000
    );
    // An explicit zero is a real price, not a missing one.
    assert_eq!(
        snap.models["free-model"]
            .pricing
            .as_ref()
            .map(|p| p.output_micros_per_1m),
        Some(0)
    );

    let only_unpriced = br#"{ "p": { "models": { "m": { "id": "m" } } } }"#;
    let snap = parse_models_dev_catalog(only_unpriced, "2026-12-08").unwrap();
    assert!(snap.models["m"].pricing.is_none());
    let catalog = Catalog::from_snapshot(snap);
    assert_eq!(catalog.estimate_1m_blended_cost("m"), None);
}

fn temp_path(tag: &str) -> std::path::PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("connectllm_ewma_{tag}_{nonce}"))
}

#[tokio::test]
async fn caller_errors_do_not_count_against_the_endpoint() {
    let ewma = EwmaTracker::default();
    let caller_errors = [
        LlmError::invalid_request("bad"),
        LlmError::ContextOverflow {
            message: "long".into(),
            limit: None,
            requested: None,
            provenance: Default::default(),
        },
        LlmError::ContentFiltered {
            message: "filtered".into(),
            provenance: Default::default(),
        },
        LlmError::unsupported("x", "ep", "m"),
        LlmError::Cancelled,
    ];
    for err in &caller_errors {
        assert!(!ewma.record_failure("ep", "m", err).await, "{err:?}");
    }
    assert!(ewma.metrics("ep", "m").await.is_none());

    let health_errors = [
        LlmError::RateLimited {
            message: "slow".into(),
            retry_after: Some(Duration::from_secs(1)),
            provenance: Default::default(),
        },
        LlmError::transient("reset"),
        LlmError::LocalResourceExhausted {
            kind: LocalResourceKind::QueueFull,
            message: "busy".into(),
            provenance: Default::default(),
        },
    ];
    for err in &health_errors {
        assert!(ewma.record_failure("ep", "m", err).await, "{err:?}");
    }
    assert_eq!(ewma.metrics("ep", "m").await.unwrap().samples, 3);
}

#[tokio::test]
async fn nan_alpha_falls_back_and_snapshots_stay_finite() {
    let ewma = EwmaTracker::new(f64::NAN);
    ewma.record_success("ep", "m", Some(100), 10, 1_000, 0, 10)
        .await;
    ewma.record_success("ep", "m", Some(200), 10, 1_000, 0, 10)
        .await;
    let m = ewma.metrics("ep", "m").await.unwrap();
    assert!(m.ewma_ttft_ms.is_finite(), "{m:?}");

    let path = temp_path("nan").with_extension("json");
    ewma.save_to_path(&path).await.unwrap();
    let reloaded = EwmaTracker::default();
    assert!(reloaded.load_from_path(&path).await.unwrap());
    assert!(reloaded.metrics("ep", "m").await.is_some());
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn unknown_routes_rank_after_measured_ones() {
    let ewma = EwmaTracker::default();
    ewma.record_success("slow", "m", Some(5_000), 10, 20_000, 0, 10)
        .await;
    let measured = ewma.latency_score("slow", "m").await;
    let unknown = ewma.latency_score("never-seen", "m").await;
    assert!(unknown > measured, "{unknown} <= {measured}");
}

#[tokio::test]
async fn concurrent_saves_do_not_collide_on_a_shared_temp_file() {
    let ewma = std::sync::Arc::new(EwmaTracker::default());
    ewma.record_success("ep", "m", Some(10), 10, 100, 0, 10)
        .await;
    let dir = temp_path("concurrent");
    let path = dir.join("state.json");
    let saves = (0..16).map(|_| {
        let ewma = ewma.clone();
        let path = path.clone();
        tokio::spawn(async move { ewma.save_to_path(&path).await })
    });
    for res in futures_util::future::join_all(saves).await {
        res.unwrap().unwrap();
    }
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    let loaded = EwmaTracker::default();
    assert!(loaded.load_from_path(&path).await.unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn corrupt_state_file_is_an_error_and_leaves_tracker_empty() {
    let path = temp_path("corrupt").with_extension("json");
    std::fs::write(
        &path,
        b"{\"schema_version\":1,\"entries\":[{\"endpoint\":\"e\"",
    )
    .unwrap();
    let ewma = EwmaTracker::default();
    assert!(ewma.load_from_path(&path).await.is_err());
    assert!(ewma.snapshot().await.entries.is_empty());
    let _ = std::fs::remove_file(&path);
}
