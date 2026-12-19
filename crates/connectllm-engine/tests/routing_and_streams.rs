use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, DiscoveredModel,
    ErrorProvenance, FinishReason, LlmError, LocalModelInstance, Message, ModelCapabilities,
    ModelDiscovery, ModelLifecycle, ResponseMeta, RoutingPolicy, SmartStrategy, StreamEvent, Usage,
    WireProtocol,
};
use connectllm_engine::ewma::EwmaTracker;
use connectllm_engine::interceptor::{RetryInterceptor, RetryPolicy};
use connectllm_engine::pii::PiiPolicy;
use connectllm_engine::protocols::InProcessBackend;
use connectllm_engine::{Client, EndpointEntry, LocalRoutingThresholds};
use futures_util::StreamExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone)]
enum Reply {
    Ok,
    Fail(LlmError),
    /// The stream opens fine but its first item is this error.
    StreamFirstFail(LlmError),
    /// The stream sends `MessageStart` and then fails before any content.
    StreamStartThenFail(LlmError),
    /// The stream sends some text and then stops without `MessageEnd`.
    StreamCut,
    AfterContent(LlmError),
    /// A full stream followed by an event after `MessageEnd`.
    StreamWithTrailer,
}

/// Records the model of every upstream call and answers with a fixed reply.
struct ScriptChat {
    reply: Reply,
    models: Mutex<Vec<String>>,
}

impl ScriptChat {
    fn new(reply: Reply) -> Arc<Self> {
        Arc::new(Self {
            reply,
            models: Mutex::new(Vec::new()),
        })
    }

    fn calls(&self) -> usize {
        self.models.lock().unwrap().len()
    }

    fn models(&self) -> Vec<String> {
        self.models.lock().unwrap().clone()
    }
}

fn ok_response(model: String) -> ChatResponse {
    let mut resp = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
    resp.meta = {
        let mut meta = ResponseMeta::default();
        meta.resolved_model = model;
        meta
    };
    resp
}

fn start(model: &str) -> StreamEvent {
    StreamEvent::MessageStart {
        endpoint: "ep".into(),
        model: model.into(),
        provider_request_id: None,
    }
}

fn text(t: &str) -> StreamEvent {
    StreamEvent::TextDelta {
        block_index: 0,
        text: t.into(),
        logprob: None,
    }
}

fn end(model: &str) -> StreamEvent {
    StreamEvent::MessageEnd {
        finish_reason: FinishReason::Stop,
        usage: Usage::default(),
        meta: {
            let mut meta = ResponseMeta::default();
            meta.resolved_model = model.into();
            meta
        },
    }
}

impl ChatModel for ScriptChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            self.models.lock().unwrap().push(req.model.clone());
            match &self.reply {
                Reply::Fail(err) | Reply::StreamFirstFail(err) => Err(err.clone()),
                _ => Ok(ok_response(req.model)),
            }
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            self.models.lock().unwrap().push(req.model.clone());
            let m = req.model.as_str();
            let items: Vec<Result<StreamEvent, LlmError>> = match &self.reply {
                Reply::Fail(err) => return Err(err.clone()),
                Reply::StreamFirstFail(err) => vec![Err(err.clone())],
                Reply::StreamStartThenFail(err) => vec![Ok(start(m)), Err(err.clone())],
                Reply::AfterContent(err) => vec![Ok(start(m)), Ok(text("hi")), Err(err.clone())],
                Reply::StreamCut => vec![Ok(start(m)), Ok(text("partial"))],
                Reply::StreamWithTrailer => {
                    vec![Ok(start(m)), Ok(text("hi")), Ok(end(m)), Ok(text("late"))]
                }
                Reply::Ok => vec![Ok(start(m)), Ok(text("hi")), Ok(end(m))],
            };
            Ok(Box::pin(futures_util::stream::iter(items))
                as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

struct CountingDiscovery {
    ids: Vec<String>,
    lists: AtomicUsize,
}

impl ModelDiscovery for CountingDiscovery {
    fn list_models<'a>(
        &'a self,
        _ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            self.lists.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .ids
                .iter()
                .map(|id| {
                    let mut model = DiscoveredModel::default();
                    model.id = id.clone();
                    model
                })
                .collect())
        })
    }
}

struct FixedLifecycle {
    instances: Vec<LocalModelInstance>,
}

impl ModelLifecycle for FixedLifecycle {
    fn list_models<'a>(
        &'a self,
        _ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        Box::pin(async move { Ok(self.instances.clone()) })
    }

    fn load_model<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _model: &'a str,
        _context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async { Ok(()) })
    }

    fn unload_model<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async { Ok(()) })
    }
}

fn endpoint(id: &str, protocol: WireProtocol, chat: Arc<ScriptChat>) -> EndpointEntry {
    EndpointEntry::new(id, protocol).with_chat(chat)
}

fn chain(entries: &[(&str, &str)]) -> Vec<(String, String)> {
    entries
        .iter()
        .map(|(e, m)| (e.to_string(), m.to_string()))
        .collect()
}

fn req(model: &str) -> ChatRequest {
    ChatRequest::new(model, vec![Message::user("hi")])
}

fn transient() -> LlmError {
    LlmError::transient("upstream reset")
}

fn is_invalid(err: &LlmError) -> bool {
    matches!(err, LlmError::InvalidRequest { .. })
}

#[tokio::test]
async fn a_route_name_without_a_model_is_never_sent_upstream() {
    let chat = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, chat.clone()))
        .build();

    for route in ["route:fastest", "route:cheapest", "route:zdr"] {
        let smart = CallContext::smart(SmartStrategy::LocalFirst);
        let err = client.chat(&smart, req(route)).await.unwrap_err();
        assert!(is_invalid(&err), "{route}: {err:?}");

        let bad_chain = CallContext::smart(SmartStrategy::LocalFirst)
            .with_fallback_chain(chain(&[("a", route)]));
        let err = client.chat(&bad_chain, req("gpt-5.4")).await.unwrap_err();
        assert!(is_invalid(&err), "{route}: {err:?}");

        let pinned = CallContext::pinned("a", route);
        let err = client.chat(&pinned, req("gpt-5.4")).await.unwrap_err();
        assert!(is_invalid(&err), "{route}: {err:?}");
    }
    assert_eq!(chat.calls(), 0);

    // A suffixed model in a chain is sent as its base model.
    let suffixed = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a", "gpt-5.4:nitro")]));
    client.chat(&suffixed, req("route:fastest")).await.unwrap();
    assert_eq!(chat.models(), vec!["gpt-5.4"]);
}

#[tokio::test]
async fn a_suffix_cannot_change_a_pinned_model() {
    let chat = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, chat.clone()))
        .build();
    let ctx = CallContext::pinned("a", "gpt-5.4");

    for model in ["gpt-5.4-mini:nitro", "gpt-5.4-mini:floor", "gpt-5.4:local"] {
        let err = client.chat(&ctx, req(model)).await.unwrap_err();
        assert!(is_invalid(&err), "{model}: {err:?}");
    }
    assert_eq!(chat.calls(), 0);

    // The same model with a strategy suffix is accepted and sent without the suffix.
    client.chat(&ctx, req("gpt-5.4:nitro")).await.unwrap();
    assert_eq!(chat.models(), vec!["gpt-5.4"]);
}

#[tokio::test]
async fn zdr_and_local_requirements_hold_on_pinned_contexts_without_drift() {
    let plain = ScriptChat::new(Reply::Ok);
    let zdr = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("plain", WireProtocol::OpenAiChat, plain.clone()))
        .register_endpoint(endpoint("zdr", WireProtocol::OpenAiChat, zdr.clone()).with_zdr(true))
        .build();

    let ctx = CallContext::pinned("plain", "gpt-5.4").with_require_zdr(true);
    assert!(client.chat(&ctx, req("gpt-5.4")).await.is_err());
    let ctx = CallContext::pinned("plain", "gpt-5.4").with_require_local(true);
    assert!(client.chat(&ctx, req("gpt-5.4")).await.is_err());
    assert_eq!((plain.calls(), zdr.calls()), (0, 0));

    let ctx = CallContext::pinned("zdr", "gpt-5.4").with_require_zdr(true);
    client.chat(&ctx, req("gpt-5.4")).await.unwrap();
    assert_eq!(zdr.calls(), 1);

    // `false` leaves a pinned context alone; a fallback chain is ignored on it.
    let ctx = CallContext::pinned("plain", "gpt-5.4")
        .with_require_zdr(false)
        .with_fallback_chain(chain(&[("zdr", "gpt-5.4")]));
    assert!(matches!(ctx.routing, RoutingPolicy::Pinned { .. }));
}

#[tokio::test]
async fn smart_routing_only_considers_endpoints_that_serve_the_model() {
    let anthropic = ScriptChat::new(Reply::Ok);
    let openai = ScriptChat::new(Reply::Ok);
    let listed = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint(
            "a-anthropic",
            WireProtocol::AnthropicMessages,
            anthropic.clone(),
        ))
        .register_endpoint(endpoint(
            "b-openai",
            WireProtocol::OpenAiChat,
            openai.clone(),
        ))
        .register_endpoint(
            endpoint("c-listed", WireProtocol::OpenAiChat, listed.clone()).with_discovery(
                Arc::new(CountingDiscovery {
                    ids: vec!["house-model".into()],
                    lists: AtomicUsize::new(0),
                }),
            ),
        )
        .build();
    let ctx = CallContext::smart(SmartStrategy::Fastest);

    let resp = client.chat(&ctx, req("claude-sonnet-4-6")).await.unwrap();
    assert_eq!(resp.meta.resolved_model, "claude-sonnet-4-6");
    assert_eq!(anthropic.calls(), 1);

    client.chat(&ctx, req("gpt-5.4")).await.unwrap();
    assert_eq!(openai.calls(), 1);

    client.chat(&ctx, req("house-model")).await.unwrap();
    assert_eq!(listed.calls(), 1);

    let err = client.chat(&ctx, req("no-such-model")).await.unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    assert_eq!(
        (anthropic.calls(), openai.calls(), listed.calls()),
        (1, 1, 1)
    );
}

#[tokio::test]
async fn endpoints_without_latency_history_do_not_rank_fastest() {
    let fresh = ScriptChat::new(Reply::Ok);
    let measured = ScriptChat::new(Reply::Ok);
    let ewma = Arc::new(EwmaTracker::default());
    ewma.record_success("b-measured", "gpt-5.4", Some(4_000), 10, 9_000, 0, 10)
        .await;
    let client = Client::builder()
        .register_endpoint(endpoint("a-fresh", WireProtocol::OpenAiChat, fresh.clone()))
        .register_endpoint(endpoint(
            "b-measured",
            WireProtocol::OpenAiChat,
            measured.clone(),
        ))
        .with_ewma_tracker(ewma)
        .build();
    client
        .chat(&CallContext::smart(SmartStrategy::Fastest), req("gpt-5.4"))
        .await
        .unwrap();
    assert_eq!((fresh.calls(), measured.calls()), (0, 1));
}

#[tokio::test]
async fn model_not_found_fails_over_to_the_next_candidate() {
    let missing = ScriptChat::new(Reply::Fail(LlmError::InvalidRequest {
        message: "The model `m` does not exist".into(),
        provenance: Box::new({
            let mut prov = ErrorProvenance::default();
            prov.http_status = Some(404);
            prov
        }),
    }));
    let good = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, missing.clone()))
        .register_endpoint(endpoint("b", WireProtocol::OpenAiChat, good.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a", "m"), ("b", "m")]));
    client.chat(&ctx, req("m")).await.unwrap();
    assert_eq!((missing.calls(), good.calls()), (1, 1));

    // A plain bad request is the caller's fault and does not fail over.
    let bad = ScriptChat::new(Reply::Fail(LlmError::InvalidRequest {
        message: "bad temperature".into(),
        provenance: Box::new({
            let mut prov = ErrorProvenance::default();
            prov.http_status = Some(400);
            prov
        }),
    }));
    let other = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, bad.clone()))
        .register_endpoint(endpoint("b", WireProtocol::OpenAiChat, other.clone()))
        .build();
    assert!(client.chat(&ctx, req("m")).await.is_err());
    assert_eq!(other.calls(), 0);
}

#[tokio::test]
async fn an_error_as_the_first_stream_item_fails_over() {
    let broken = ScriptChat::new(Reply::StreamFirstFail(transient()));
    let good = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, broken.clone()))
        .register_endpoint(endpoint("b", WireProtocol::OpenAiChat, good.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a", "m"), ("b", "m")]));
    let events: Vec<_> = client
        .chat_stream(&ctx, req("m"))
        .await
        .unwrap()
        .collect()
        .await;
    assert!(events.iter().all(Result::is_ok), "{events:?}");
    assert!(matches!(
        events.last(),
        Some(Ok(StreamEvent::MessageEnd { .. }))
    ));
    assert_eq!((broken.calls(), good.calls()), (1, 1));
}

#[tokio::test]
async fn an_error_right_after_message_start_fails_over_without_replaying_the_start() {
    let broken = ScriptChat::new(Reply::StreamStartThenFail(transient()));
    let good = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, broken.clone()))
        .register_endpoint(endpoint("b", WireProtocol::OpenAiChat, good.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a", "m"), ("b", "m")]));
    let events: Vec<_> = client
        .chat_stream(&ctx, req("m"))
        .await
        .unwrap()
        .collect()
        .await;
    assert!(events.iter().all(Result::is_ok), "{events:?}");
    let starts = events
        .iter()
        .filter(|e| matches!(e, Ok(StreamEvent::MessageStart { .. })))
        .count();
    assert_eq!(starts, 1, "{events:?}");
    assert!(matches!(
        events.last(),
        Some(Ok(StreamEvent::MessageEnd { .. }))
    ));
    assert_eq!((broken.calls(), good.calls()), (1, 1));
}

#[tokio::test]
async fn an_error_right_after_message_start_is_retried() {
    let broken = ScriptChat::new(Reply::StreamStartThenFail(transient()));
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, broken.clone()))
        .with_interceptor(fast_retry(3))
        .build();
    let result = client
        .chat_stream(&CallContext::pinned("a", "m"), req("m"))
        .await;
    assert!(result.is_err());
    assert_eq!(broken.calls(), 3);
}

#[tokio::test]
async fn a_healthy_stream_replays_its_preamble_in_order() {
    let good = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, good))
        .with_interceptor(fast_retry(3))
        .build();
    let events: Vec<_> = client
        .chat_stream(&CallContext::pinned("a", "m"), req("m"))
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(events[0], Ok(StreamEvent::MessageStart { .. })));
    assert!(matches!(events[1], Ok(StreamEvent::TextDelta { .. })));
    assert!(matches!(events[2], Ok(StreamEvent::MessageEnd { .. })));
    assert_eq!(events.len(), 3);
}

#[tokio::test]
async fn a_stream_ends_with_exactly_one_terminal_event() {
    let cut = ScriptChat::new(Reply::StreamCut);
    let trailer = ScriptChat::new(Reply::StreamWithTrailer);
    let client = Client::builder()
        .register_endpoint(endpoint("cut", WireProtocol::OpenAiChat, cut))
        .register_endpoint(endpoint("trailer", WireProtocol::OpenAiChat, trailer))
        .build();

    let events: Vec<_> = client
        .chat_stream(&CallContext::pinned("cut", "m"), req("m"))
        .await
        .unwrap()
        .collect()
        .await;
    match events.last() {
        Some(Err(LlmError::Transient {
            message,
            provenance,
        })) => {
            assert!(message.contains("before terminal event"), "{message}");
            assert_eq!(provenance.model.as_deref(), Some("m"));
        }
        other => panic!("expected a Transient error last, got {other:?}"),
    }

    let events: Vec<_> = client
        .chat_stream(&CallContext::pinned("trailer", "m"), req("m"))
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.last(),
        Some(Ok(StreamEvent::MessageEnd { .. }))
    ));
    assert_eq!(events.len(), 3, "{events:?}");
}

#[tokio::test]
async fn model_listings_are_cached_between_calls() {
    let chat = ScriptChat::new(Reply::Ok);
    let discovery = Arc::new(CountingDiscovery {
        ids: vec!["house-model".into()],
        lists: AtomicUsize::new(0),
    });
    let client = Client::builder()
        .register_endpoint(
            endpoint("a", WireProtocol::OpenAiChat, chat.clone()).with_discovery(discovery.clone()),
        )
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst);
    for _ in 0..3 {
        client.chat(&ctx, req("house-model")).await.unwrap();
    }
    assert_eq!(chat.calls(), 3);
    assert_eq!(discovery.lists.load(Ordering::SeqCst), 1);

    let uncached = Client::builder()
        .register_endpoint(
            endpoint("a", WireProtocol::OpenAiChat, chat.clone()).with_discovery(discovery.clone()),
        )
        .with_discovery_ttl(Duration::ZERO)
        .build();
    for _ in 0..2 {
        uncached.chat(&ctx, req("house-model")).await.unwrap();
    }
    assert_eq!(discovery.lists.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn local_first_needs_the_requested_model_loaded_not_any_model() {
    let local = ScriptChat::new(Reply::Ok);
    let cloud = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(
            endpoint("a-local", WireProtocol::OllamaNative, local.clone())
                .with_local(true)
                .with_lifecycle(Arc::new(FixedLifecycle {
                    instances: vec![{
                        let mut instance = LocalModelInstance::default();
                        instance.id = "some-other-model".into();
                        instance.loaded = true;
                        instance.queue_depth = Some(0);
                        instance
                    }],
                })),
        )
        .register_endpoint(endpoint("b-cloud", WireProtocol::OpenAiChat, cloud.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a-local", "wanted"), ("b-cloud", "wanted")]));
    client.chat(&ctx, req("wanted")).await.unwrap();
    assert_eq!((local.calls(), cloud.calls()), (0, 1));
}

#[tokio::test]
async fn local_first_leaves_room_for_the_requested_generation() {
    let make = |id, window| {
        let mut instance = LocalModelInstance::default();
        instance.id = "wanted".into();
        instance.loaded = true;
        instance.active_context_window = Some(window);
        endpoint(id, WireProtocol::OllamaNative, ScriptChat::new(Reply::Ok))
            .with_local(true)
            .with_lifecycle(Arc::new(FixedLifecycle {
                instances: vec![instance],
            }))
    };
    let client = Client::builder()
        .register_endpoint(make("a-small", 8192))
        .register_endpoint(make("b-large", 16384))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a-small", "wanted"), ("b-large", "wanted")]));
    let request = ChatRequest::new("wanted", vec![Message::user("x".repeat(28000))]);
    assert_eq!(
        client.explain_chat(&ctx, &request).await.unwrap()[0].endpoint,
        "a-small"
    );
    let longer = request.with_max_output_tokens(2048);
    assert_eq!(
        client.explain_chat(&ctx, &longer).await.unwrap()[0].endpoint,
        "b-large"
    );
}

#[tokio::test]
async fn a_rate_limited_endpoint_is_skipped_until_its_retry_after_passes() {
    let limited = ScriptChat::new(Reply::Fail(LlmError::RateLimited {
        message: "slow down".into(),
        retry_after: Some(Duration::from_secs(30)),
        provenance: Default::default(),
    }));
    let spare = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, limited.clone()))
        .register_endpoint(endpoint("b", WireProtocol::OpenAiChat, spare.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a", "m"), ("b", "m")]));
    client.chat(&ctx, req("m")).await.unwrap();
    client.chat(&ctx, req("m")).await.unwrap();
    assert_eq!((limited.calls(), spare.calls()), (1, 2));

    // With only the cooling endpoint left, the call fails fast with the remaining wait.
    let only_a =
        CallContext::smart(SmartStrategy::LocalFirst).with_fallback_chain(chain(&[("a", "m")]));
    match client.chat(&only_a, req("m")).await.unwrap_err() {
        LlmError::RateLimited {
            retry_after: Some(wait),
            ..
        } => assert!(wait <= Duration::from_secs(30) && wait > Duration::from_secs(20)),
        other => panic!("{other:?}"),
    }
    assert_eq!(limited.calls(), 1);
}

fn fast_retry(max_attempts: u32) -> RetryInterceptor {
    RetryInterceptor::new({
        let mut policy = RetryPolicy::default();
        policy.max_attempts = max_attempts;
        policy.base_backoff = Duration::ZERO;
        policy.max_backoff = Duration::from_secs(10);
        policy.jitter = false;
        policy
    })
}

#[tokio::test]
async fn retries_and_failover_share_one_attempt_budget() {
    let chats: Vec<_> = (0..3)
        .map(|_| ScriptChat::new(Reply::Fail(transient())))
        .collect();
    let mut builder = Client::builder().with_interceptor(fast_retry(3));
    for (i, chat) in chats.iter().enumerate() {
        builder = builder.register_endpoint(endpoint(
            &format!("e{i}"),
            WireProtocol::OpenAiChat,
            chat.clone(),
        ));
    }
    let client = builder.build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst).with_fallback_chain(chain(&[
        ("e0", "m"),
        ("e1", "m"),
        ("e2", "m"),
    ]));
    assert!(client.chat(&ctx, req("m")).await.is_err());
    let total: usize = chats.iter().map(|c| c.calls()).sum();
    assert_eq!(total, 3, "one failover round, not three");

    // A single endpoint still gets the full retry budget.
    let single = ScriptChat::new(Reply::Fail(transient()));
    let client = Client::builder()
        .register_endpoint(endpoint("only", WireProtocol::OpenAiChat, single.clone()))
        .with_interceptor(fast_retry(3))
        .build();
    assert!(
        client
            .chat(&CallContext::pinned("only", "m"), req("m"))
            .await
            .is_err()
    );
    assert_eq!(single.calls(), 3);
}

#[tokio::test]
async fn auth_errors_are_left_to_the_transport_refresh() {
    let expired = ScriptChat::new(Reply::Fail(LlmError::auth_expired("token revoked")));
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, expired.clone()))
        .with_interceptor(fast_retry(3))
        .build();
    let err = client
        .chat(&CallContext::pinned("a", "m"), req("m"))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::AuthExpired { .. }));
    assert_eq!(expired.calls(), 1);
}

#[tokio::test]
async fn a_retry_after_longer_than_max_backoff_is_returned_not_shortened() {
    let limited = ScriptChat::new(Reply::Fail(LlmError::RateLimited {
        message: "come back in a minute".into(),
        retry_after: Some(Duration::from_secs(60)),
        provenance: Default::default(),
    }));
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, limited.clone()))
        .with_interceptor(fast_retry(3))
        .build();
    let started = std::time::Instant::now();
    let err = client
        .chat(&CallContext::pinned("a", "m"), req("m"))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::RateLimited { .. }));
    assert_eq!(limited.calls(), 1);
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn cheapest_breaks_price_ties_by_measured_latency() {
    let unmeasured = ScriptChat::new(Reply::Ok);
    let measured = ScriptChat::new(Reply::Ok);
    let ewma = Arc::new(EwmaTracker::default());
    ewma.record_success("b-measured", "gpt-5.4", Some(300), 10, 900, 0, 10)
        .await;
    let client = Client::builder()
        .register_endpoint(endpoint(
            "a-unmeasured",
            WireProtocol::OpenAiChat,
            unmeasured.clone(),
        ))
        .register_endpoint(endpoint(
            "b-measured",
            WireProtocol::OpenAiChat,
            measured.clone(),
        ))
        .with_ewma_tracker(ewma)
        .build();
    client
        .chat(&CallContext::smart(SmartStrategy::Cheapest), req("gpt-5.4"))
        .await
        .unwrap();
    assert_eq!((unmeasured.calls(), measured.calls()), (0, 1));
}

struct MockInProcess {
    queue_depth: AtomicUsize,
    calls: AtomicUsize,
}

impl InProcessBackend for MockInProcess {
    fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some({
            let mut caps = ModelCapabilities::default();
            caps.local = true;
            caps.zdr = true;
            caps
        })
    }

    fn infer<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok({
                let mut resp =
                    ChatResponse::new(Message::assistant("local-inproc"), FinishReason::Stop);
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = "inproc".into();
                    meta.resolved_protocol = "inproc".into();
                    meta.resolved_model = req.model;
                    meta
                };
                resp
            })
        })
    }

    fn infer_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn instances<'a>(
        &'a self,
        _ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        Box::pin(async move {
            Ok(vec![{
                let mut instance = LocalModelInstance::default();
                instance.id = "qwen3-local".into();
                instance.loaded = true;
                instance.quantization = Some("Q4_K_M".into());
                instance.active_context_window = Some(16384);
                instance.vram_used_bytes = Some(4_000_000_000);
                instance.queue_depth = Some(self.queue_depth.load(Ordering::SeqCst) as u32);
                instance
            }])
        })
    }

    fn load<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _model: &'a str,
        _context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async { Ok(()) })
    }

    fn unload<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async { Ok(()) })
    }
}

struct MockCloudChat {
    calls: AtomicUsize,
}

impl ChatModel for MockCloudChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some(ModelCapabilities::default())
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok({
                let mut resp =
                    ChatResponse::new(Message::assistant("cloud-overflow"), FinishReason::Stop);
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = "cloud".into();
                    meta.resolved_protocol = "openai_chat".into();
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
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn hybrid_local_first_overflows_on_saturation_and_pii_pins_to_local() {
    let inproc = Arc::new(MockInProcess {
        queue_depth: AtomicUsize::new(0),
        calls: AtomicUsize::new(0),
    });
    let cloud = Arc::new(MockCloudChat {
        calls: AtomicUsize::new(0),
    });

    let mut cloud_entry = EndpointEntry::new("cloud", connectllm_core::WireProtocol::OpenAiChat);
    cloud_entry.chat = Some(cloud.clone());

    let client = Client::builder()
        .with_in_process("inproc", inproc.clone())
        .register_endpoint(cloud_entry)
        .with_pii_policy(PiiPolicy::PinToLocalOnly)
        .with_local_routing_thresholds({
            let mut thresholds = LocalRoutingThresholds::default();
            thresholds.max_queue_depth = 2;
            thresholds.require_loaded = true;
            thresholds
        })
        .build();

    let smart_ctx = CallContext::smart(SmartStrategy::LocalFirst);

    // 1. Local queue depth = 0 <= 2 -> routes to local in-process backend.
    let r1 = client
        .chat(
            &smart_ctx,
            ChatRequest::new("qwen3-local", vec![Message::user("clean prompt")]),
        )
        .await
        .unwrap();
    assert_eq!(r1.text(), "local-inproc");
    assert_eq!(inproc.calls.load(Ordering::SeqCst), 1);

    // 2. Local queue depth saturated (5 > 2) on clean prompt -> overflows to cloud!
    inproc.queue_depth.store(5, Ordering::SeqCst);
    let r2 = client
        .chat(
            &smart_ctx,
            ChatRequest::new("gpt-5.4-mini", vec![Message::user("clean prompt")]),
        )
        .await
        .unwrap();
    assert_eq!(r2.text(), "cloud-overflow");
    assert_eq!(cloud.calls.load(Ordering::SeqCst), 1);

    // 3. Prompt containing PII (SSN) pinned strictly to cloud MUST be blocked!
    let pinned_cloud_ctx = CallContext::pinned("cloud", "gpt-5.4-mini");
    let err = client
        .chat(
            &pinned_cloud_ctx,
            ChatRequest::new(
                "gpt-5.4-mini",
                vec![Message::user("My SSN is 123-45-6789 please summarize")],
            ),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }));
    // Cloud call count must remain unchanged!
    assert_eq!(cloud.calls.load(Ordering::SeqCst), 1);

    // 4. Same PII prompt on Smart(LocalFirst) is forced to local even if local is saturated (never leaks to cloud).
    let r4 = client
        .chat(
            &smart_ctx,
            ChatRequest::new(
                "qwen3-local",
                vec![Message::user("token sk-abcdefghijklmnop12345")],
            ),
        )
        .await
        .unwrap();
    assert_eq!(r4.text(), "local-inproc");
    assert_eq!(cloud.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn audit_chain_local_constraint_is_enforced() {
    let remote = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(endpoint("remote", WireProtocol::OpenAiChat, remote.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::Fastest)
        .with_fallback_chain(chain(&[("remote", "test:local")]));
    let result = client.chat(&ctx, req("route:fastest")).await;
    assert_eq!(remote.calls(), 0, "sent models {:?}", remote.models());
    assert!(result.is_err());
}

#[tokio::test]
async fn audit_shared_budget_prices_each_client_independently() {
    let guard = connectllm_engine::interceptor::BudgetGuardInterceptor::new(Some(1));
    let remote = ScriptChat::new(Reply::Ok);
    let _first = Client::builder()
        .register_endpoint(
            endpoint("ep", WireProtocol::OpenAiChat, ScriptChat::new(Reply::Ok)).with_local(true),
        )
        .with_interceptor(guard.clone())
        .build();
    let second = Client::builder()
        .register_endpoint(endpoint("ep", WireProtocol::OpenAiChat, remote.clone()))
        .with_interceptor(guard)
        .build();
    let result = second
        .chat(
            &CallContext::pinned("ep", "gpt-5.4"),
            req("gpt-5.4").with_max_output_tokens(100),
        )
        .await;
    assert_eq!(remote.calls(), 0);
    assert!(result.is_err());
}

#[test]
fn audit_no_sensitive_headers_in_transport_debug() {
    let mut cfg = connectllm_engine::transport::TransportConfig::default();
    cfg.default_headers
        .push(("authorization".into(), "fixture-only".into()));
    assert!(!format!("{cfg:?}").contains("fixture-only"));
}

#[test]
fn audit_cache_key_scan() {
    let mut request = req("model");
    request.cache_affinity_key = Some("test@example.com".into());
    assert!(!connectllm_engine::pii::PiiScanner::scan_request(&request).is_empty());
}

#[tokio::test]
async fn diligence_retry_budget_smaller_than_chain() {
    let a = ScriptChat::new(Reply::Fail(transient()));
    let b = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .with_interceptor(fast_retry(1))
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, a.clone()))
        .register_endpoint(endpoint("b", WireProtocol::OpenAiChat, b.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(chain(&[("a", "m"), ("b", "m")]));
    let _ = client.chat(&ctx, req("m")).await;
    assert_eq!(a.calls() + b.calls(), 1);
    assert!(client.chat_stream(&ctx, req("m")).await.is_err());
    assert_eq!(a.calls(), 2);
    assert_eq!(b.calls(), 0);
}

#[tokio::test]
async fn diligence_discovery_honors_operation_flags() {
    struct EmbeddingDiscovery;
    impl ModelDiscovery for EmbeddingDiscovery {
        fn list_models<'a>(
            &'a self,
            _: &'a CallContext,
        ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
            Box::pin(async {
                let mut m = DiscoveredModel::default();
                m.id = "vectors".into();
                m.supports_embeddings = true;
                m.supports_chat = false;
                Ok(vec![m])
            })
        }
    }
    let backend = ScriptChat::new(Reply::Ok);
    let client = Client::builder()
        .register_endpoint(
            endpoint("a", WireProtocol::OpenAiChat, backend.clone())
                .with_discovery(Arc::new(EmbeddingDiscovery)),
        )
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst);
    assert!(client.list_chat_models(&ctx, "a").await.unwrap().is_empty());
    let _ = client.chat(&ctx, req("vectors")).await;
    assert_eq!(backend.calls(), 0);
}

#[tokio::test]
async fn diligence_coalesce_concurrent_discovery_misses() {
    struct Discovery(AtomicUsize);
    impl ModelDiscovery for Discovery {
        fn list_models<'a>(
            &'a self,
            _: &'a CallContext,
        ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
            Box::pin(async {
                self.0.fetch_add(1, Ordering::SeqCst);
                tokio::task::yield_now().await;
                let mut m = DiscoveredModel::default();
                m.id = "house".into();
                m.supports_chat = true;
                Ok(vec![m])
            })
        }
    }
    let discovery = Arc::new(Discovery(AtomicUsize::new(0)));
    let client = Client::builder()
        .register_endpoint(
            endpoint("a", WireProtocol::OpenAiChat, ScriptChat::new(Reply::Ok))
                .with_discovery(discovery.clone()),
        )
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst);
    let calls =
        futures_util::future::join_all((0..16).map(|_| client.chat(&ctx, req("house")))).await;
    assert!(calls.iter().all(Result::is_ok));
    assert_eq!(discovery.0.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cancellation_after_message_end_is_silent() {
    let client = Client::builder()
        .register_endpoint(endpoint(
            "ep",
            WireProtocol::OpenAiChat,
            ScriptChat::new(Reply::Ok),
        ))
        .build();
    let ctx = CallContext::pinned("ep", "m");
    let mut stream = client.chat_stream(&ctx, req("m")).await.unwrap();
    loop {
        if matches!(
            stream.next().await.unwrap().unwrap(),
            StreamEvent::MessageEnd { .. }
        ) {
            break;
        }
    }
    ctx.cancel.cancel();
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn midstream_rate_limit_cools_following_dispatch() {
    let a = ScriptChat::new(Reply::AfterContent(LlmError::RateLimited {
        message: "pause".into(),
        retry_after: Some(Duration::from_secs(30)),
        provenance: Default::default(),
    }));
    let client = Client::builder()
        .register_endpoint(endpoint("a", WireProtocol::OpenAiChat, a.clone()))
        .build();
    let ctx = CallContext::pinned("a", "m").with_retries(false);
    let first = client
        .chat_stream(&ctx, req("m"))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        first.last(),
        Some(Err(LlmError::RateLimited { .. }))
    ));
    let _ = client.chat(&ctx, req("m")).await;
    assert_eq!(a.calls(), 1);
}

#[tokio::test]
async fn preview_ranks_for_the_workload_without_dispatching() {
    use connectllm_core::ModelPricing;
    use connectllm_engine::catalog::{Catalog, CatalogModelEntry};
    let mut catalog = Catalog::builtin().to_snapshot("2026-12-19");
    let mut builder = Client::builder();
    let chat = ScriptChat::new(Reply::Ok);
    let ewma = Arc::new(EwmaTracker::default());
    for (id, input, output, ttft, tokens) in [("a", 1, 10, 10, 10), ("b", 3, 5, 250, 100)] {
        catalog.models.insert(
            id.into(),
            CatalogModelEntry::new(id, "openai", Default::default())
                .with_pricing(ModelPricing::new(input * 1_000_000, output * 1_000_000)),
        );
        builder = builder.register_endpoint(endpoint(id, WireProtocol::OpenAiChat, chat.clone()));
        ewma.record_success(id, id, Some(ttft), tokens, 1000, 0, 1)
            .await;
    }
    let client = builder
        .with_catalog(Arc::new(Catalog::from_snapshot(catalog)))
        .with_ewma_tracker(ewma)
        .build();
    for (strategy, expected) in [
        (SmartStrategy::FirstToken, "a"),
        (SmartStrategy::Completion, "b"),
        (SmartStrategy::Cheapest, "b"),
        (SmartStrategy::EstimatedCost, "a"),
    ] {
        let ctx =
            CallContext::smart(strategy).with_fallback_chain(chain(&[("a", "a"), ("b", "b")]));
        let request = ChatRequest::new("work", vec![Message::user("x".repeat(40000))])
            .with_max_output_tokens(100);
        let ranked = client.preview_chat_targets(&ctx, &request).await.unwrap();
        assert_eq!(ranked[0].0, expected);
        let report = client.explain_chat(&ctx, &request).await.unwrap();
        assert_eq!(report[0].endpoint, expected);
        assert!(report[0].reservation_microdollars.unwrap() > 0);
        assert!(report[0].metrics.is_some());
    }
    assert_eq!(chat.calls(), 0);
}

#[tokio::test]
async fn sticky_target_removal_preserves_the_other_ranks() {
    let mut builder = Client::builder();
    for id in ["a", "b", "c"] {
        builder = builder.register_endpoint(endpoint(
            id,
            WireProtocol::OpenAiChat,
            ScriptChat::new(Reply::Ok),
        ));
    }
    let client = builder.build();
    for n in 0..50 {
        let mut request = req("m");
        request.cache_affinity_key = Some(n.to_string());
        let ctx = CallContext::smart(SmartStrategy::CacheSticky);
        let mut full = client
            .preview_chat_targets(
                &ctx.clone()
                    .with_fallback_chain(chain(&[("a", "m"), ("b", "m"), ("c", "m")])),
                &request,
            )
            .await
            .unwrap();
        full.retain(|(id, _)| id != "b");
        assert_eq!(
            client
                .preview_chat_targets(
                    &ctx.with_fallback_chain(chain(&[("a", "m"), ("c", "m")])),
                    &request
                )
                .await
                .unwrap(),
            full
        );
    }
}

#[test]
fn redaction_is_explicit_and_leaves_non_user_messages_intact() {
    use connectllm_engine::pii::PiiScanner;
    let mut request = ChatRequest::new(
        "m",
        vec![
            Message::user("alice@example.com"),
            Message::assistant("bob@example.com"),
            Message::user("ok"),
        ],
    );
    assert_eq!(PiiScanner::redact_user_text(&mut request), 1);
    assert_eq!(request.messages[0], Message::user("[REDACTED]"));
    assert_eq!(request.messages[1], Message::assistant("bob@example.com"));
    assert_eq!(request.messages[2], Message::user("ok"));
    assert!(!PiiScanner::scan_request(&request).is_empty());
}
