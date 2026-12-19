#[cfg(feature = "tower")]
use connectllm_core::ContentBlock;
use connectllm_core::{
    AuthSigner, BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse,
    FinishReason, LlmError, Message, ModelCapabilities, RawHttpRequest, RawTransport, ResponseMeta,
    StreamEvent, TrustedHostPolicy, Usage, WireProtocol,
};
use connectllm_engine::auth::{DynamicTokenSigner, TokenSource};
use connectllm_engine::interceptor::{
    BudgetGuardInterceptor, CancellationInterceptor, RetryInterceptor, RetryPolicy,
};
use connectllm_engine::transport::{HttpTransport, RawHttpEndpoint, TransportConfig};
use connectllm_engine::vcr::{StreamPacing, VcrInterceptor, VcrMode};
use connectllm_engine::{Client, EndpointEntry};
use futures_util::StreamExt;
use http::Method;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

struct ScriptedMock {
    calls: AtomicUsize,
    mode: MockBehavior,
}

enum MockBehavior {
    RetryThenOk { fail_count: usize },
    TerminalQuota,
    FailMidStreamAfterFirstEvent,
    DelayThenOk(Duration),
    SlowStream(usize),
    FixedCost(u64),
    PanicIfCalled,
}

impl ChatModel for ScriptedMock {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some(ModelCapabilities::default())
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.mode {
                MockBehavior::RetryThenOk { fail_count } => {
                    if n < *fail_count {
                        Err(LlmError::RateLimited {
                            message: "429".into(),
                            retry_after: Some(Duration::from_millis(1)),
                            provenance: Default::default(),
                        })
                    } else {
                        Ok({
                            let mut resp = ChatResponse::new(
                                Message::assistant("recovered"),
                                FinishReason::Stop,
                            );
                            resp.usage = {
                                let mut usage = Usage::default();
                                usage.input_tokens = 10;
                                usage.output_tokens = 5;
                                usage.cost_microdollars = Some(120);
                                usage
                            };
                            resp.meta = {
                                let mut meta = ResponseMeta::default();
                                meta.resolved_endpoint = "mock".into();
                                meta.resolved_protocol = "mock".into();
                                meta.resolved_model = req.model;
                                meta
                            };
                            resp
                        })
                    }
                }
                MockBehavior::TerminalQuota => Err(LlmError::QuotaExceeded {
                    message: "quota hit".into(),
                    provenance: Default::default(),
                }),
                MockBehavior::DelayThenOk(d) => {
                    tokio::time::sleep(*d).await;
                    Ok(ChatResponse::new(
                        Message::assistant("late"),
                        FinishReason::Stop,
                    ))
                }
                MockBehavior::FixedCost(cost) => Ok({
                    let mut resp =
                        ChatResponse::new(Message::assistant("paid"), FinishReason::Stop);
                    resp.usage = {
                        let mut usage = Usage::default();
                        usage.input_tokens = 10;
                        usage.output_tokens = 10;
                        usage.cost_microdollars = Some(*cost);
                        usage
                    };
                    resp.meta = {
                        let mut meta = ResponseMeta::default();
                        meta.resolved_endpoint = "mock".into();
                        meta.resolved_protocol = "mock".into();
                        meta.resolved_model = req.model;
                        meta
                    };
                    resp
                }),
                MockBehavior::PanicIfCalled => {
                    panic!("upstream should not be called during replay!")
                }
                _ => unreachable!(),
            }
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.mode {
                MockBehavior::FailMidStreamAfterFirstEvent => {
                    let s = async_stream::stream! {
                        yield Ok(StreamEvent::MessageStart {
                            endpoint: "mock".into(),
                            model: req.model.clone(),
                            provider_request_id: None,
                        });
                        yield Ok(StreamEvent::TextDelta {
                            block_index: 0,
                            text: "partial".into(),
                            logprob: None,
                        });
                        yield Err(LlmError::transient("mid-stream reset"));
                    };
                    Ok(Box::pin(s) as BoxStream<'static, Result<StreamEvent, LlmError>>)
                }
                MockBehavior::SlowStream(count) => {
                    let total = *count;
                    let model = req.model.clone();
                    let s = async_stream::stream! {
                        yield Ok(StreamEvent::MessageStart {
                            endpoint: "mock".into(),
                            model: model.clone(),
                            provider_request_id: None,
                        });
                        for i in 0..total {
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            yield Ok(StreamEvent::TextDelta {
                                block_index: 0,
                                text: format!("t{i} "),
                                logprob: None,
                            });
                        }
                        yield Ok(StreamEvent::MessageEnd {
                            finish_reason: FinishReason::Stop,
                            usage: { let mut usage = Usage::default(); usage.input_tokens = 5; usage.output_tokens = total as u64; usage },
                            meta: { let mut meta = ResponseMeta::default(); meta.resolved_endpoint = "mock".into(); meta.resolved_protocol = "mock".into(); meta.resolved_model = model; meta },
                        });
                    };
                    Ok(Box::pin(s) as BoxStream<'static, Result<StreamEvent, LlmError>>)
                }
                MockBehavior::PanicIfCalled => {
                    panic!("upstream stream should not be called on replay!")
                }
                _ => unreachable!(),
            }
        })
    }
}

fn nominal_price() -> connectllm_core::ModelPricing {
    let mut pricing = connectllm_core::ModelPricing::default();
    pricing.input_micros_per_1m = 1;
    pricing.output_micros_per_1m = 1;
    pricing
}

fn client_with_mock(
    mock: Arc<ScriptedMock>,
    interceptors: Vec<Arc<dyn connectllm_engine::interceptor::Interceptor>>,
) -> Client {
    let mut entry = EndpointEntry::new("mock", WireProtocol::OpenResponses);
    entry.chat = Some(mock);
    let mut builder = Client::builder().register_endpoint(entry);
    for i in interceptors {
        builder = builder.with_interceptor(i);
    }
    builder.build()
}

#[tokio::test]
async fn retry_recovers_rate_limit_and_never_retries_mid_stream_or_terminal() {
    let mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::RetryThenOk { fail_count: 2 },
    });
    let client = client_with_mock(
        mock.clone(),
        vec![Arc::new(RetryInterceptor::new({
            let mut policy = RetryPolicy::default();
            policy.max_attempts = 3;
            policy.base_backoff = Duration::from_millis(1);
            policy.max_backoff = Duration::from_millis(5);
            policy.jitter = false;
            policy
        }))],
    );
    let ctx = CallContext::pinned("mock", "m1");
    let resp = client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .unwrap();
    assert_eq!(resp.text(), "recovered");
    assert_eq!(resp.meta.attempt_count, 3);
    assert_eq!(mock.calls.load(Ordering::SeqCst), 3);

    // Terminal QuotaExceeded must NOT retry.
    let terminal_mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::TerminalQuota,
    });
    let client2 = client_with_mock(
        terminal_mock.clone(),
        vec![Arc::new(RetryInterceptor::default())],
    );
    let err = client2
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::QuotaExceeded { .. }));
    assert_eq!(terminal_mock.calls.load(Ordering::SeqCst), 1);

    // Mid-stream failure after first event must NOT retry.
    let stream_mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::FailMidStreamAfterFirstEvent,
    });
    let client3 = client_with_mock(
        stream_mock.clone(),
        vec![Arc::new(RetryInterceptor::default())],
    );
    let mut stream = client3
        .chat_stream(&ctx, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .unwrap();
    let mut saw_err = false;
    while let Some(item) = stream.next().await {
        if item.is_err() {
            saw_err = true;
        }
    }
    assert!(saw_err);
    assert_eq!(stream_mock.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cancellation_aborts_unary_and_streaming_immediately() {
    let mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::DelayThenOk(Duration::from_secs(5)),
    });
    let client = client_with_mock(mock, vec![Arc::new(CancellationInterceptor)]);
    let cancel = CancellationToken::new();
    let ctx = CallContext::pinned("mock", "m1").with_cancel(cancel.clone());
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(15)).await;
        cancel.cancel();
    });
    let err = client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .unwrap_err();
    assert_eq!(err, LlmError::Cancelled);

    // Streaming cancellation
    let stream_mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::SlowStream(100),
    });
    let client2 = client_with_mock(stream_mock, vec![Arc::new(CancellationInterceptor)]);
    let cancel2 = CancellationToken::new();
    let ctx2 = CallContext::pinned("mock", "m1").with_cancel(cancel2.clone());
    let mut stream = client2
        .chat_stream(&ctx2, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .unwrap();
    let _first = stream.next().await.unwrap().unwrap();
    cancel2.cancel();
    let next_ev = stream.next().await.unwrap();
    assert_eq!(next_ev, Err(LlmError::Cancelled));
}

#[tokio::test]
async fn budget_guard_enforces_microdollar_cap() {
    let mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::FixedCost(600),
    });
    // "m1" has no catalog price; under a cap an unpriced call is refused unless a fallback
    // price is set. The mock reports its own cost, which is what gets settled.
    let budget =
        Arc::new(BudgetGuardInterceptor::new(Some(1_000)).with_fallback_price(nominal_price()));
    let client = client_with_mock(mock, vec![budget.clone()]);
    let ctx = CallContext::pinned("mock", "m1");

    client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("1")]))
        .await
        .unwrap();
    assert_eq!(budget.spent_microdollars(), 600);
    client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("2")]))
        .await
        .unwrap();
    assert_eq!(budget.spent_microdollars(), 1200);

    // Next call must be blocked pre-flight.
    let err = client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("3")]))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::QuotaExceeded { .. }));
}

#[tokio::test]
async fn with_interceptor_accepts_typed_arc_bare_and_dyn_arc() {
    use connectllm_engine::interceptor::{Interceptor, TracingInterceptor};

    let mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::FixedCost(250),
    });
    let mut entry = EndpointEntry::new("mock", WireProtocol::OpenResponses);
    entry.chat = Some(mock);

    // "m1" has no catalog price; under a cap an unpriced call is refused unless a fallback
    // price is set. The mock reports its own cost, which is what gets settled.
    let budget =
        Arc::new(BudgetGuardInterceptor::new(Some(1_000)).with_fallback_price(nominal_price()));
    let dyn_interceptor: Arc<dyn Interceptor> = Arc::new(TracingInterceptor);

    let client = Client::builder()
        .register_endpoint(entry)
        .with_interceptor(Arc::clone(&budget))
        .with_interceptor(TracingInterceptor)
        .with_interceptor(dyn_interceptor)
        .build();

    let ctx = CallContext::pinned("mock", "m1");
    client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .unwrap();
    assert_eq!(budget.spent_microdollars(), 250);
}

#[tokio::test]
async fn vcr_records_and_replays_unary_and_paced_stream_without_upstream() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("connectllm_vcr_test_{nonce}"));

    // 1. Record unary & stream
    let rec_vcr = Arc::new(VcrInterceptor::new(&dir, VcrMode::Record));
    let unary_mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::FixedCost(50),
    });
    let rec_client = client_with_mock(unary_mock, vec![rec_vcr.clone()]);
    let ctx = CallContext::pinned("mock", "m1");
    let req = ChatRequest::new("m1", vec![Message::user("deterministic")]);
    let first = rec_client.chat(&ctx, req.clone()).await.unwrap();
    assert!(!first.meta.replayed_from_vcr);

    let stream_mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::SlowStream(2),
    });
    let rec_stream_client = client_with_mock(stream_mock, vec![rec_vcr]);
    // A cancelled recording leaves neither a visible cassette nor a staging file.
    let mut cancelled = rec_stream_client
        .chat_stream(&ctx, req.clone())
        .await
        .unwrap();
    cancelled.next().await.unwrap().unwrap();
    drop(cancelled);
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        1,
        "only the unary cassette"
    );
    let mut s = rec_stream_client
        .chat_stream(&ctx, req.clone())
        .await
        .unwrap();
    while let Some(ev) = s.next().await {
        ev.unwrap();
    }

    // 2. Replay with a panicking upstream to guarantee zero network/model invocation.
    let replay_vcr = Arc::new(
        VcrInterceptor::new(&dir, VcrMode::Replay).with_stream_pacing({
            let mut pacing = StreamPacing::default();
            pacing.ttft = Duration::from_millis(1);
            pacing.per_event = Duration::from_millis(1);
            pacing
        }),
    );
    let panic_mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::PanicIfCalled,
    });
    let replay_client = client_with_mock(panic_mock, vec![replay_vcr]);
    let replayed = replay_client.chat(&ctx, req.clone()).await.unwrap();
    assert!(replayed.meta.replayed_from_vcr);
    assert_eq!(replayed.text(), "paid");

    let mut rs = replay_client.chat_stream(&ctx, req).await.unwrap();
    let mut saw_replayed_end = false;
    while let Some(ev) = rs.next().await {
        if let StreamEvent::MessageEnd { meta, .. } = ev.unwrap() {
            saw_replayed_end = meta.replayed_from_vcr;
        }
    }
    assert!(saw_replayed_end);

    let _ = std::fs::remove_dir_all(&dir);
}

struct CountingTokenSource {
    fetches: AtomicUsize,
}

impl TokenSource for CountingTokenSource {
    fn fetch_token<'a>(
        &'a self,
        _force_refresh: bool,
    ) -> BoxFuture<'a, Result<connectllm_core::SecretString, LlmError>> {
        Box::pin(async move {
            let n = self.fetches.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(connectllm_core::SecretString::from(format!("tok_{n}")))
        })
    }
}

#[tokio::test]
async fn dynamic_token_signer_caches_and_refreshes_on_flag() {
    let src = Arc::new(CountingTokenSource {
        fetches: AtomicUsize::new(0),
    });
    let signer = DynamicTokenSigner::bearer(
        src.clone(),
        TrustedHostPolicy::https_hosts(["api.openai.com"]),
    );

    let mut req1 = http::Request::builder().body(Vec::new()).unwrap();
    signer.sign_request(&mut req1, false).await.unwrap();
    assert_eq!(req1.headers()["authorization"], "Bearer tok_1");

    // Cached second call does not re-fetch.
    let mut req2 = http::Request::builder().body(Vec::new()).unwrap();
    signer.sign_request(&mut req2, false).await.unwrap();
    assert_eq!(req2.headers()["authorization"], "Bearer tok_1");
    assert_eq!(src.fetches.load(Ordering::SeqCst), 1);

    // Refresh flag forces token rotation.
    let mut req3 = http::Request::builder().body(Vec::new()).unwrap();
    signer.sign_request(&mut req3, true).await.unwrap();
    assert_eq!(req3.headers()["authorization"], "Bearer tok_2");
    assert_eq!(src.fetches.load(Ordering::SeqCst), 2);
}

#[test]
fn sap_recovers_fenced_and_trailing_comma_json() {
    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Judge {
        score: u8,
        tags: Vec<String>,
    }

    let messy = "Here is the evaluation:\n```json\n{\n  \"score\": 5,\n  \"tags\": [\"accurate\", \"concise\",],\n}\n```\nHope that helps!";
    let parsed: Judge = connectllm_engine::sap::parse_typed(messy).unwrap();
    assert_eq!(
        parsed,
        Judge {
            score: 5,
            tags: vec!["accurate".into(), "concise".into()],
        }
    );
}

#[cfg(feature = "tower")]
#[tokio::test]
async fn tower_compat_adapter_forwards_calls() {
    use tower::Service;
    let mock = Arc::new(ScriptedMock {
        calls: AtomicUsize::new(0),
        mode: MockBehavior::FixedCost(10),
    });
    let client = Arc::new(client_with_mock(mock, Vec::new()));
    let mut svc = connectllm_engine::tower_compat::TowerChatService::new(client);
    let resp = svc
        .call((
            CallContext::pinned("mock", "m1"),
            ChatRequest::new("m1", vec![Message::user("tower")]),
        ))
        .await
        .unwrap();
    assert_eq!(resp.text(), "paid");
    let _unused = ContentBlock::text("ok");
}

#[tokio::test]
async fn raw_http_endpoint_rejects_injected_auth_and_host_headers() {
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let signer = Arc::new(connectllm_engine::auth::NoAuthSigner::localhost());
    let raw = RawHttpEndpoint {
        endpoint_id: "local".into(),
        base_url: "http://127.0.0.1:11434".into(),
        transport,
        signer,
    };
    let ctx = CallContext::pinned("local", "m");

    for bad_hdr in [
        "authorization",
        "Authorization",
        "x-api-key",
        "x-goog-api-key",
        "x-amz-security-token",
        "Host",
        "cookie",
    ] {
        let err = raw
            .send_raw(
                &ctx,
                RawHttpRequest {
                    method: Method::GET,
                    relative_path: "/v1/models".into(),
                    headers: vec![(bad_hdr.into(), "injected".into())],
                    body: None,
                },
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, LlmError::InvalidRequest { .. }),
            "expected InvalidRequest for injected header `{bad_hdr}`, got {err:?}"
        );
    }
}

#[test]
fn pii_scanner_does_not_false_positive_on_zeros_or_non_iin() {
    use connectllm_engine::pii::{PiiKind, PiiScanner};

    let mut hits = Vec::new();
    PiiScanner::scan_text("order 0000000000000", &mut hits);
    PiiScanner::scan_text("tracking 0000-0000-0000-0000", &mut hits);
    PiiScanner::scan_text("id 1234567890123452", &mut hits);
    assert!(hits.is_empty());

    // Valid Visa test card (starts with 4, Luhn-valid) still detected
    let mut cc_hits = Vec::new();
    PiiScanner::scan_text("card 4111-1111-1111-1111", &mut cc_hits);
    assert!(cc_hits.contains(&PiiKind::CreditCard));
}

#[tokio::test]
async fn dynamic_token_signer_ttl_and_concurrent_refresh_dedup() {
    struct CountingSource {
        calls: AtomicUsize,
    }
    impl TokenSource for CountingSource {
        fn fetch_token<'a>(
            &'a self,
            _force_refresh: bool,
        ) -> BoxFuture<'a, Result<connectllm_core::SecretString, LlmError>> {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(connectllm_core::SecretString::from(format!("tok_{n}")))
            })
        }
    }

    let src = Arc::new(CountingSource {
        calls: AtomicUsize::new(0),
    });
    let signer = Arc::new(
        DynamicTokenSigner::bearer(
            src.clone(),
            TrustedHostPolicy::https_hosts(["api.example.com"]),
        )
        .with_ttl(Duration::from_millis(60)),
    );

    // Concurrent refresh=true calls should deduplicate via generation tracking
    let mut r1 = http::Request::builder()
        .uri("https://api.example.com/v1")
        .body(Vec::new())
        .unwrap();
    let mut r2 = http::Request::builder()
        .uri("https://api.example.com/v1")
        .body(Vec::new())
        .unwrap();
    let s1 = signer.clone();
    let s2 = signer.clone();
    tokio::join!(
        async move { s1.sign_request(&mut r1, true).await.unwrap() },
        async move { s2.sign_request(&mut r2, true).await.unwrap() }
    );
    assert_eq!(src.calls.load(Ordering::SeqCst), 1);

    // Wait past TTL -> next sign_request refreshes automatically
    tokio::time::sleep(Duration::from_millis(75)).await;
    let mut r3 = http::Request::builder()
        .uri("https://api.example.com/v1")
        .body(Vec::new())
        .unwrap();
    signer.sign_request(&mut r3, false).await.unwrap();
    assert_eq!(src.calls.load(Ordering::SeqCst), 2);
    assert_eq!(r3.headers()["authorization"], "Bearer tok_2");
}

#[tokio::test]
async fn client_rerank_and_embed_enforce_pii_and_zero_cost_local() {
    use connectllm_core::{
        EmbeddingModel, EmbeddingRequest, EmbeddingResponse, RerankModel, RerankRequest,
        RerankResponse, RerankResult,
    };
    use connectllm_engine::pii::PiiPolicy;

    struct MockLocalRankEmbed;
    impl EmbeddingModel for MockLocalRankEmbed {
        fn embed<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: EmbeddingRequest,
        ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
            Box::pin(async move {
                Ok({
                    let mut resp = EmbeddingResponse::default();
                    resp.embeddings = vec![vec![0.1, 0.2]];
                    resp.dimensions = 2;
                    resp.usage = {
                        let mut usage = Usage::default();
                        usage.input_tokens = 4;
                        usage
                    };
                    resp.meta = {
                        let mut meta = ResponseMeta::default();
                        meta.resolved_endpoint = "local".into();
                        meta.resolved_model = req.model;
                        meta
                    };
                    resp
                })
            })
        }
    }
    impl RerankModel for MockLocalRankEmbed {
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
                        relevance_score: 0.99,
                    }];
                    resp.usage = {
                        let mut usage = Usage::default();
                        usage.input_tokens = 6;
                        usage
                    };
                    resp.meta = {
                        let mut meta = ResponseMeta::default();
                        meta.resolved_endpoint = "local".into();
                        meta.resolved_model = req.model;
                        meta
                    };
                    resp
                })
            })
        }
    }

    let backend = Arc::new(MockLocalRankEmbed);
    let mut local_ep = EndpointEntry::new("local", WireProtocol::OpenAiChat);
    local_ep.embeddings = Some(backend.clone());
    local_ep.rerank = Some(backend);
    local_ep.local = true;
    local_ep.zdr = true;

    let mut cloud_ep = EndpointEntry::new("cloud", WireProtocol::OpenAiChat);
    cloud_ep.embeddings = Some(Arc::new(MockLocalRankEmbed));
    cloud_ep.rerank = Some(Arc::new(MockLocalRankEmbed));

    let client = Client::builder()
        .register_endpoint(local_ep)
        .register_endpoint(cloud_ep)
        .with_pii_policy(PiiPolicy::PinToLocalOnly)
        .build();

    // PII in embed pinned to non-local cloud MUST be blocked
    let cloud_ctx = CallContext::pinned("cloud", "bge");
    let err = client
        .embed(
            &cloud_ctx,
            EmbeddingRequest::new("bge", vec!["SSN 123-45-6789".into()]),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }));

    // Smart rerank with PII routes strictly to local and sets local cost = Some(0)
    let smart_ctx = CallContext::smart(connectllm_core::SmartStrategy::Fastest);
    let rr = client
        .rerank(&smart_ctx, {
            let mut req = RerankRequest::new(
                "bge-reranker",
                "email alice@example.com",
                vec!["doc a".into()],
            );
            req.top_n = Some(1);
            req
        })
        .await
        .unwrap();
    assert_eq!(rr.meta.resolved_endpoint, "local");
    assert_eq!(rr.usage.cost_microdollars, Some(0));
    assert_eq!(rr.results.len(), 1);
}
