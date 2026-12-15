use connectllm_core::{
    BoxFuture, BoxStream, CallContext, CancellationToken, ChatModel, ChatRequest, ChatResponse,
    EmbeddingModel, EmbeddingRequest, EmbeddingResponse, FinishReason, LlmError, Message,
    ModelCapabilities, ModelPricing, ResponseMeta, StreamEvent, Usage, WireProtocol,
};
use connectllm_engine::catalog::Catalog;
use connectllm_engine::interceptor::{BudgetGuardInterceptor, Interceptor, Next};
use connectllm_engine::vcr::{VcrInterceptor, VcrMode};
use connectllm_engine::{Client, EndpointEntry};
use futures_util::StreamExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;

const PRICED_MODEL: &str = "gpt-5.4";

#[derive(Clone, Copy)]
enum Mode {
    /// Answers once the gate gives a permit; reports 10 output tokens and no cost.
    Gated,
    /// Fails with a rate limit asking for a 1 ms wait.
    RateLimited,
    /// Streams a start and 400 bytes of text, then never finishes.
    StalledStream,
    /// Streams a usage update and then fails.
    UsageThenError,
    /// A complete stream reporting a fixed cost.
    PaidStream,
    PartialFailure,
    Pending,
}

struct Mock {
    mode: Mode,
    gate: Arc<Semaphore>,
    calls: AtomicUsize,
}

impl Mock {
    fn new(mode: Mode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            gate: Arc::new(Semaphore::new(1_000)),
            calls: AtomicUsize::new(0),
        })
    }

    fn gated() -> Arc<Self> {
        Arc::new(Self {
            mode: Mode::Gated,
            gate: Arc::new(Semaphore::new(0)),
            calls: AtomicUsize::new(0),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

fn usage(output_tokens: u64, cost: Option<u64>) -> Usage {
    let mut usage = Usage::default();
    usage.output_tokens = output_tokens;
    usage.cost_microdollars = cost;
    usage
}

impl ChatModel for Mock {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Mode::RateLimited = self.mode {
                return Err(LlmError::RateLimited {
                    message: "slow down".into(),
                    retry_after: Some(Duration::from_millis(1)),
                    provenance: Default::default(),
                });
            }
            self.gate.acquire().await.unwrap().forget();
            Ok({
                let mut resp = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
                resp.usage = usage(10, None);
                resp.meta = {
                    let mut meta = ResponseMeta::default();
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
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if matches!(self.mode, Mode::Pending) {
                return std::future::pending().await;
            }
            if matches!(self.mode, Mode::PartialFailure) {
                let mut err = LlmError::transient("malformed payload");
                let p = err.provenance_mut().unwrap();
                p.provider_request_id = Some("upstream".into());
                let mut u = usage(0, None);
                u.mark_counts(false, true);
                u.cache_write_5m_tokens = Some(1);
                u.cache_write_1h_tokens = Some(1);
                p.usage = Some(u);
                return Err(err);
            }
            let start = StreamEvent::MessageStart {
                endpoint: "ep".into(),
                model: req.model.clone(),
                provider_request_id: None,
            };
            let stream: BoxStream<'static, Result<StreamEvent, LlmError>> = match self.mode {
                Mode::StalledStream => Box::pin(
                    futures_util::stream::iter(vec![
                        Ok(start),
                        Ok(StreamEvent::TextDelta {
                            block_index: 0,
                            text: "x".repeat(400),
                            logprob: None,
                        }),
                    ])
                    .chain(futures_util::stream::pending()),
                ),
                Mode::UsageThenError => Box::pin(futures_util::stream::iter(vec![
                    Ok(start),
                    Ok(StreamEvent::UsageUpdate {
                        usage: usage(5, Some(77)),
                    }),
                    Err(LlmError::transient("connection reset")),
                ])),
                _ => Box::pin(futures_util::stream::iter(vec![
                    Ok(start),
                    Ok(StreamEvent::MessageEnd {
                        finish_reason: FinishReason::Stop,
                        usage: usage(10, Some(500)),
                        meta: {
                            let mut meta = ResponseMeta::default();
                            meta.resolved_model = req.model;
                            meta
                        },
                    }),
                ])),
            };
            Ok(stream)
        })
    }
}

struct CountingEmbed {
    calls: AtomicUsize,
}

impl EmbeddingModel for CountingEmbed {
    fn embed<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok({
                let mut resp = EmbeddingResponse::default();
                resp.embeddings = vec![vec![0.0]];
                resp.dimensions = 1;
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 10;
                    usage
                };
                resp
            })
        })
    }
}

fn client(mock: Arc<Mock>, budget: Option<BudgetGuardInterceptor>) -> Client {
    let mut builder = Client::builder()
        .register_endpoint(EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_chat(mock));
    if let Some(budget) = budget {
        builder = builder.with_interceptor(budget);
    }
    builder.build()
}

fn priced_request(max_output_tokens: u32) -> ChatRequest {
    ChatRequest::new(PRICED_MODEL, vec![Message::user("hi")])
        .with_max_output_tokens(max_output_tokens)
}

/// The two-byte message plus framing rounds up to two input tokens.
fn reservation_for(max_output: u64) -> u64 {
    let pricing = Catalog::builtin()
        .resolve(PRICED_MODEL)
        .and_then(|c| c.pricing.clone())
        .expect("builtin price");
    let mut quote = usage(max_output, None);
    quote.input_tokens = 2;
    quote.estimate_cost_microdollars(&pricing)
}

fn is_quota(err: &LlmError) -> bool {
    matches!(err, LlmError::QuotaExceeded { .. })
}

#[tokio::test]
async fn concurrent_calls_cannot_overspend_the_global_cap() {
    let per_call = reservation_for(10_000);
    assert!(per_call > 0);
    let mock = Mock::gated();
    let budget = BudgetGuardInterceptor::new(Some(per_call * 2 + per_call / 2));
    let client = client(mock.clone(), Some(budget.clone()));
    let ctx = CallContext::pinned("ep", PRICED_MODEL);

    let calls: Vec<_> = (0..5)
        .map(|_| {
            let (client, ctx) = (client.clone(), ctx.clone());
            tokio::spawn(async move { client.chat(&ctx, priced_request(10_000)).await })
        })
        .collect();
    // Let every call reach the upstream gate or be refused.
    for _ in 0..100 {
        if mock.calls() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(mock.calls(), 2, "only two reservations fit under the cap");
    assert_eq!(budget.reserved_microdollars(), per_call * 2);

    mock.gate.add_permits(5);
    let results: Vec<_> = futures_util::future::join_all(calls)
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 2);
    assert!(
        results
            .iter()
            .filter_map(|r| r.as_ref().err())
            .all(is_quota)
    );
    // Settled at the real usage (10 output tokens), not the reservation.
    assert_eq!(budget.reserved_microdollars(), 0);
    assert_eq!(budget.spent_microdollars(), 150 * 2);
}

#[tokio::test]
async fn an_unknown_price_fails_closed_under_a_cap() {
    let mock = Mock::new(Mode::Gated);
    let ctx = CallContext::pinned("ep", "mystery-model");
    let req = ChatRequest::new("mystery-model", vec![Message::user("hi")]);

    let capped = client(
        mock.clone(),
        Some(BudgetGuardInterceptor::new(Some(1_000_000))),
    );
    let err = capped.chat(&ctx, req.clone()).await.unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");

    // A per-call cap is enforced by the default chain too.
    let default_chain = client(mock.clone(), None);
    let err = default_chain
        .chat(
            &ctx.clone().with_budget_cap_microdollars(1_000_000),
            req.clone(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    assert_eq!(mock.calls(), 0);

    let with_fallback = client(
        mock.clone(),
        Some(
            BudgetGuardInterceptor::new(Some(1_000_000)).with_fallback_price({
                let mut pricing = ModelPricing::default();
                pricing.input_micros_per_1m = 1_000_000;
                pricing.output_micros_per_1m = 1_000_000;
                pricing
            }),
        ),
    );
    with_fallback.chat(&ctx, req.clone()).await.unwrap();
    // Without any cap an unpriced call is allowed.
    default_chain.chat(&ctx, req).await.unwrap();
    assert_eq!(mock.calls(), 2);
}

#[tokio::test]
async fn the_per_context_cap_limits_each_call_not_the_running_total() {
    let mock = Mock::new(Mode::Gated);
    let client = client(mock.clone(), None);
    let per_call = reservation_for(1_000);
    let ctx = CallContext::pinned("ep", PRICED_MODEL).with_budget_cap_microdollars(per_call);
    for _ in 0..3 {
        client.chat(&ctx, priced_request(1_000)).await.unwrap();
    }
    let err = client
        .chat(&ctx, priced_request(100_000))
        .await
        .unwrap_err();
    assert!(is_quota(&err), "{err:?}");
    assert_eq!(mock.calls(), 3);
    assert_eq!(client.budget().unwrap().spent_microdollars(), 150 * 3);
}

#[tokio::test]
async fn streams_that_stop_early_are_settled_with_what_they_used() {
    let budget = BudgetGuardInterceptor::new(Some(u64::MAX));
    let stalled = client(Mock::new(Mode::StalledStream), Some(budget.clone()));
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    let mut stream = stalled
        .chat_stream(&ctx, priced_request(10_000))
        .await
        .unwrap();
    stream.next().await.unwrap().unwrap();
    stream.next().await.unwrap().unwrap();
    assert_eq!(budget.reserved_microdollars(), reservation_for(10_000));
    drop(stream);
    assert_eq!(budget.reserved_microdollars(), 0);
    // 400 bytes of output is about 100 tokens.
    assert_eq!(budget.spent_microdollars(), reservation_for(100));

    let budget = BudgetGuardInterceptor::new(Some(u64::MAX));
    let failing = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat)
                .with_chat(Mock::new(Mode::UsageThenError)),
        )
        .with_interceptor(budget.clone())
        .without_retry()
        .build();
    let events: Vec<_> = failing
        .chat_stream(&ctx, priced_request(10_000))
        .await
        .unwrap()
        .collect()
        .await;
    assert!(events.last().unwrap().is_err());
    assert_eq!(budget.spent_microdollars(), 77);
    assert_eq!(budget.reserved_microdollars(), 0);
}

#[tokio::test]
async fn vcr_replays_cost_nothing() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("connectllm_budget_vcr_{nonce}"));
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    let req = priced_request(100);

    let recording = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat)
                .with_chat(Mock::new(Mode::PaidStream)),
        )
        .with_interceptor(VcrInterceptor::new(&dir, VcrMode::Record))
        .build();
    let _: Vec<_> = recording
        .chat_stream(&ctx, req.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(recording.budget().unwrap().spent_microdollars(), 500);

    let (sink, mut rx) = AttemptSink::channel(2, Duration::from_secs(1));
    let replaying = Client::builder()
        .with_attempt_sink(sink)
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat)
                .with_chat(Mock::new(Mode::PaidStream)),
        )
        .with_interceptor(VcrInterceptor::new(&dir, VcrMode::Replay))
        .build();
    let events: Vec<_> = replaying
        .chat_stream(&ctx, req)
        .await
        .unwrap()
        .collect()
        .await;
    assert!(events.iter().all(Result::is_ok));
    let replay = receipt(&mut rx);
    assert_eq!(replay.outcome, AttemptOutcome::Replay);
    assert_eq!(replay.retained_microdollars, Some(0));
    assert_eq!(replay.provider_microdollars, None);
    assert_eq!(replaying.budget().unwrap().spent_microdollars(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn embeddings_go_through_the_budget_and_cancellation() {
    let embed = Arc::new(CountingEmbed {
        calls: AtomicUsize::new(0),
    });
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_embeddings(embed.clone()),
        )
        .with_interceptor(BudgetGuardInterceptor::new(Some(100)))
        .build();
    let ctx = CallContext::pinned("ep", "text-embedding-3-large");
    // 4,000 bytes is about 1,000 tokens at $0.13 per million: 130 microdollars, over the cap.
    let big = EmbeddingRequest::new("text-embedding-3-large", vec!["x".repeat(4_000)]);
    let err = client.embed(&ctx, big).await.unwrap_err();
    assert!(is_quota(&err), "{err:?}");
    assert_eq!(embed.calls.load(Ordering::SeqCst), 0);

    let small = EmbeddingRequest::new("text-embedding-3-large", vec!["hello".into()]);
    client.embed(&ctx, small.clone()).await.unwrap();
    assert_eq!(embed.calls.load(Ordering::SeqCst), 1);
    // 10 input tokens cost 1.3 microdollars, rounded up to 2 for this operation.
    assert_eq!(client.budget().unwrap().spent_microdollars(), 2);

    let cancel = CancellationToken::new();
    cancel.cancel();
    let err = client
        .embed(&ctx.clone().with_cancel(cancel), small)
        .await
        .unwrap_err();
    assert_eq!(err, LlmError::Cancelled);
}

#[tokio::test]
async fn the_default_chain_retries_and_can_be_turned_off() {
    let mock = Mock::new(Mode::RateLimited);
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    let req = priced_request(10);
    let defaults = client(mock.clone(), None);
    assert!(defaults.chat(&ctx, req.clone()).await.is_err());
    assert_eq!(mock.calls(), 3);

    let mock = Mock::new(Mode::RateLimited);
    let no_retry = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_chat(mock.clone()),
        )
        .without_retry()
        .build();
    assert!(no_retry.chat(&ctx, req.clone()).await.is_err());
    assert_eq!(mock.calls(), 1);

    let mock = Mock::new(Mode::RateLimited);
    let bare = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_chat(mock.clone()),
        )
        .without_default_interceptors()
        .build();
    assert!(bare.chat(&ctx, req).await.is_err());
    assert_eq!(mock.calls(), 1);
    assert!(bare.budget().is_none());
}

/// Records how much the budget guard had reserved when this interceptor ran.
struct SeesReservation {
    budget: BudgetGuardInterceptor,
    seen: Arc<AtomicUsize>,
}

impl Interceptor for SeesReservation {
    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        self.seen.store(
            self.budget.reserved_microdollars() as usize,
            Ordering::SeqCst,
        );
        next.run_chat(ctx, req)
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        next.run_chat_stream(ctx, req)
    }
}

#[tokio::test]
async fn built_in_interceptors_take_their_place_whatever_the_order_added() {
    let budget = BudgetGuardInterceptor::new(Some(u64::MAX));
    let seen = Arc::new(AtomicUsize::new(0));
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_chat(Mock::new(Mode::Gated)),
        )
        .with_interceptor(SeesReservation {
            budget: budget.clone(),
            seen: seen.clone(),
        })
        .with_interceptor(Arc::new(budget.clone()) as Arc<dyn Interceptor>)
        .build();
    client
        .chat(
            &CallContext::pinned("ep", PRICED_MODEL),
            priced_request(1_000),
        )
        .await
        .unwrap();
    // The budget prices the final request after custom middleware.
    assert_eq!(seen.load(Ordering::SeqCst), 0);
    assert_eq!(budget.spent_microdollars(), 150);
}

struct RecordingBatch {
    submits: AtomicUsize,
}

impl connectllm_core::BatchModel for RecordingBatch {
    fn batch_capabilities(&self, _model: &str) -> connectllm_core::BatchCapabilities {
        let mut caps = connectllm_core::BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = true;
        caps.supports_external_uri = true;
        caps
    }

    fn submit_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: connectllm_core::BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<connectllm_core::BatchJob, LlmError>> {
        Box::pin(async move {
            self.submits.fetch_add(1, Ordering::SeqCst);
            Ok({
                let mut job = connectllm_core::BatchJob::new(
                    "job",
                    "ep",
                    connectllm_core::BatchState::InProgress,
                );
                job.total = 1;
                job
            })
        })
    }

    fn batch_status<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<connectllm_core::BatchJob, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn cancel_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<connectllm_core::BatchJob, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn stream_batch_results<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<
        'a,
        Result<BoxStream<'static, Result<connectllm_core::BatchRowOutcome, LlmError>>, LlmError>,
    > {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn batch_submission_reserves_every_row_and_keeps_it_as_spend() {
    let batch = Arc::new(RecordingBatch {
        submits: AtomicUsize::new(0),
    });
    let per_row = reservation_for(1_000);
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_batch(batch.clone()),
        )
        .with_interceptor(BudgetGuardInterceptor::new(Some(per_row * 3)))
        .build();
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    let rows = |n: usize| {
        connectllm_core::BatchSubmitRequest::new(
            PRICED_MODEL,
            connectllm_core::BatchInput::Inline {
                items: (0..n)
                    .map(|i| connectllm_core::BatchItem {
                        custom_id: format!("r{i}"),
                        request: priced_request(1_000),
                    })
                    .collect(),
            },
            format!("k{n}"),
        )
    };

    let err = client.submit_batch(&ctx, rows(4)).await.unwrap_err();
    assert!(is_quota(&err), "{err:?}");
    assert_eq!(batch.submits.load(Ordering::SeqCst), 0);

    client.submit_batch(&ctx, rows(2)).await.unwrap();
    assert_eq!(client.budget().unwrap().spent_microdollars(), per_row * 2);
}

/// A batch endpoint that keeps what each submit received: the rows of an inline input, or the
/// path and contents of a file input, read during the submit.
struct InputRecordingBatch {
    file_upload: bool,
    seen: std::sync::Mutex<Vec<(Option<std::path::PathBuf>, Vec<connectllm_core::BatchItem>)>>,
}

impl connectllm_core::BatchModel for InputRecordingBatch {
    fn batch_capabilities(&self, _model: &str) -> connectllm_core::BatchCapabilities {
        let mut caps = connectllm_core::BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = true;
        caps.supports_file_upload = self.file_upload;
        caps
    }

    fn submit_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: connectllm_core::BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<connectllm_core::BatchJob, LlmError>> {
        Box::pin(async move {
            let seen = match req.input {
                connectllm_core::BatchInput::Inline { items } => (None, items),
                connectllm_core::BatchInput::JsonlPath { path } => {
                    let rows = std::fs::read_to_string(&path)
                        .unwrap()
                        .lines()
                        .map(|line| serde_json::from_str(line).unwrap())
                        .collect();
                    (Some(path), rows)
                }
                other => panic!("unexpected input {other:?}"),
            };
            self.seen.lock().unwrap().push(seen);
            Ok(connectllm_core::BatchJob::new(
                "job",
                "ep",
                connectllm_core::BatchState::InProgress,
            ))
        })
    }

    fn batch_status<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<connectllm_core::BatchJob, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn cancel_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<connectllm_core::BatchJob, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn stream_batch_results<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<
        'a,
        Result<BoxStream<'static, Result<connectllm_core::BatchRowOutcome, LlmError>>, LlmError>,
    > {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn batch_files_are_checked_and_priced_from_a_private_snapshot() {
    let dir = std::env::temp_dir().join(format!(
        "connectllm_batch_file_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("in.jsonl");
    let write = |rows: &[(&str, &str)]| {
        let mut text = String::new();
        for (id, model) in rows {
            let mut request = priced_request(1_000);
            request.model = model.to_string();
            let item = connectllm_core::BatchItem {
                custom_id: id.to_string(),
                request,
            };
            text.push_str(&serde_json::to_string(&item).unwrap());
            text.push('\n');
        }
        std::fs::write(&file, text).unwrap();
    };
    let per_row = reservation_for(1_000);
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    let submit = || {
        connectllm_core::BatchSubmitRequest::new(
            PRICED_MODEL,
            connectllm_core::BatchInput::JsonlPath { path: file.clone() },
            "k",
        )
    };

    for file_upload in [true, false] {
        let batch = Arc::new(InputRecordingBatch {
            file_upload,
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let client = Client::builder()
            .register_endpoint(
                EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_batch(batch.clone()),
            )
            .with_interceptor(BudgetGuardInterceptor::new(Some(per_row * 3)))
            .build();

        // Priced like the same rows inline: over the cap with four rows, within it with two.
        write(&[("a", ""), ("b", PRICED_MODEL), ("c", ""), ("d", "")]);
        let err = client.submit_batch(&ctx, submit()).await.unwrap_err();
        assert!(is_quota(&err), "{err:?}");
        write(&[("a", ""), ("b", PRICED_MODEL)]);
        client.submit_batch(&ctx, submit()).await.unwrap();
        assert_eq!(client.budget().unwrap().spent_microdollars(), per_row * 2);

        {
            let seen = batch.seen.lock().unwrap();
            let (path, rows) = &seen[0];
            // An endpoint that takes files gets a private copy, removed once the submit returns;
            // one that does not gets the rows inline. Either way every row carries the model.
            assert_eq!(path.is_some(), file_upload);
            if let Some(path) = path {
                assert_ne!(path, &file);
                assert!(!path.exists(), "snapshot left behind: {}", path.display());
            }
            let ids: Vec<&str> = rows.iter().map(|r| r.custom_id.as_str()).collect();
            assert_eq!(ids, ["a", "b"]);
            assert!(rows.iter().all(|r| r.request.model == PRICED_MODEL));
        }

        for (rows, expected) in [
            (
                vec![("a", ""), ("a", "")],
                "missing or duplicate batch row ID",
            ),
            (vec![("", "")], "missing or duplicate batch row ID"),
            (
                vec![("a", "other-model")],
                "batch contains a different model",
            ),
        ] {
            write(&rows);
            let err = client.submit_batch(&ctx, submit()).await.unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
        }
        assert_eq!(batch.seen.lock().unwrap().len(), 1);
    }

    // The PII policy scans every row of the file.
    let batch = Arc::new(InputRecordingBatch {
        file_upload: true,
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_batch(batch.clone()),
        )
        .with_pii_policy(connectllm_engine::pii::PiiPolicy::Block)
        .build();
    let mut text = String::new();
    for (id, words) in [("a", "hello"), ("b", "mail ops@example.com")] {
        let item = connectllm_core::BatchItem {
            custom_id: id.into(),
            request: ChatRequest::new(PRICED_MODEL, vec![Message::user(words)]),
        };
        text.push_str(&serde_json::to_string(&item).unwrap());
        text.push('\n');
    }
    std::fs::write(&file, text).unwrap();
    let err = client.submit_batch(&ctx, submit()).await.unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }), "{err:?}");
    assert!(batch.seen.lock().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn audit_external_batch_requires_a_quantity_under_cap() {
    let batch = Arc::new(RecordingBatch {
        submits: AtomicUsize::new(0),
    });
    let mut rates = ModelPricing::default();
    rates.input_micros_per_1m = 1_000_000;
    rates.output_micros_per_1m = 1_000_000;
    let client = Client::builder()
        .register_endpoint(EndpointEntry::custom("ep", "fixture").with_batch(batch.clone()))
        .with_interceptor(BudgetGuardInterceptor::new(Some(1)).with_fallback_price(rates))
        .build();
    let input = connectllm_core::BatchInput::ExternalUri {
        input_uri: "gs://fixture/input".into(),
        output_uri: "gs://fixture/output".into(),
    };
    let req = connectllm_core::BatchSubmitRequest::new(PRICED_MODEL, input, "fixture");
    let result = client
        .submit_batch(&CallContext::pinned("ep", PRICED_MODEL), req)
        .await;
    assert_eq!(batch.submits.load(Ordering::SeqCst), 0);
    assert!(result.is_err());
}

#[tokio::test]
async fn audit_pinned_batch_checks_operation_retention() {
    let batch = Arc::new(RecordingBatch {
        submits: AtomicUsize::new(0),
    });
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("ep", "fixture")
                .with_zdr(true)
                .with_batch(batch.clone()),
        )
        .with_pii_policy(connectllm_engine::pii::PiiPolicy::PinToLocalOrZdr)
        .build();
    let input = connectllm_core::BatchInput::Inline {
        items: vec![connectllm_core::BatchItem {
            custom_id: "r".into(),
            request: ChatRequest::new(PRICED_MODEL, vec![Message::user("test@example.com")]),
        }],
    };
    let req = connectllm_core::BatchSubmitRequest::new(PRICED_MODEL, input, "fixture");
    let result = client
        .submit_batch(&CallContext::pinned("ep", PRICED_MODEL), req)
        .await;
    assert_eq!(batch.submits.load(Ordering::SeqCst), 0);
    assert!(result.is_err());
}

#[tokio::test]
async fn expired_deadline_never_dispatches() {
    let mock = Mock::new(Mode::Gated);
    let client = client(mock.clone(), None);
    let ctx = CallContext::pinned("ep", PRICED_MODEL).with_deadline(std::time::Instant::now());
    assert!(matches!(
        client.chat(&ctx, priced_request(100)).await,
        Err(LlmError::Cancelled)
    ));
    assert_eq!(mock.calls(), 0);
}

#[tokio::test]
async fn diligence_requested_embedding_width() {
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_embeddings(Arc::new(
                CountingEmbed {
                    calls: AtomicUsize::new(0),
                },
            )),
        )
        .build();
    let mut req = EmbeddingRequest::new("text-embedding-3-large", vec!["test".into()]);
    req.dimensions = Some(3);
    let result = client
        .embed(&CallContext::pinned("ep", "text-embedding-3-large"), req)
        .await;
    assert!(result.is_err(), "accepted {:?}", result.unwrap().embeddings);
}

#[tokio::test]
async fn diligence_ineligible_chain_member_cannot_veto_free_route() {
    use connectllm_core::SmartStrategy;
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("local", "test")
                .with_local(true)
                .with_chat(Mock::new(Mode::Gated)),
        )
        .register_endpoint(EndpointEntry::custom("cloud", "test").with_chat(Mock::new(Mode::Gated)))
        .with_interceptor(BudgetGuardInterceptor::new(Some(1)))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_require_local(true)
        .with_fallback_chain(vec![
            ("local".into(), "test".into()),
            ("cloud".into(), PRICED_MODEL.into()),
        ]);
    let res = client
        .chat(
            &ctx,
            ChatRequest::new("route:local-first", vec![Message::user("hi")]),
        )
        .await;
    assert!(
        res.is_ok(),
        "free-only request was rejected: {:?}",
        res.err()
    );
}

#[tokio::test]
async fn diligence_billable_endpoint_ignores_local_price_placeholder() {
    let mock = Mock::new(Mode::Gated);
    let mut rates = ModelPricing::default();
    rates.input_micros_per_1m = 1_000_000;
    rates.output_micros_per_1m = 1_000_000;
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("paid", "test")
                .with_billing(true)
                .with_chat(mock.clone()),
        )
        .with_interceptor(BudgetGuardInterceptor::new(Some(1)).with_fallback_price(rates))
        .build();
    let result = client
        .chat(
            &CallContext::pinned("paid", "qwen3:8b"),
            ChatRequest::new("qwen3:8b", vec![Message::user("hello")]),
        )
        .await;
    assert_eq!(
        mock.calls(),
        0,
        "result={result:?}, spend={}",
        client.budget().unwrap().spent_microdollars()
    );
}

#[tokio::test]
async fn fallback_settles_at_selected_rate_even_with_a_costlier_candidate() {
    use connectllm_core::SmartStrategy;
    let mut snapshot = Catalog::builtin().to_snapshot("fixture");
    snapshot
        .models
        .get_mut("qwen3:8b")
        .unwrap()
        .aliases
        .push("hosted-alias".into());
    let mut rates = ModelPricing::default();
    rates.output_micros_per_1m = 1_000_000;
    let client = Client::builder()
        .with_catalog(Arc::new(Catalog::from_snapshot(snapshot)))
        .register_endpoint(
            EndpointEntry::custom("a", "test")
                .with_local(true)
                .with_billing(true)
                .with_chat(Mock::new(Mode::Gated)),
        )
        .register_endpoint(EndpointEntry::custom("b", "test").with_chat(Mock::new(Mode::Gated)))
        .with_interceptor(BudgetGuardInterceptor::new(Some(10_000_000)).with_fallback_price(rates))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst).with_fallback_chain(vec![
        ("a".into(), "hosted-alias".into()),
        ("b".into(), PRICED_MODEL.into()),
    ]);
    let response = client
        .chat(
            &ctx,
            ChatRequest::new("route:local-first", vec![Message::user("hello")]),
        )
        .await
        .unwrap();
    assert_eq!(response.meta.resolved_model, "hosted-alias");
    assert_eq!(response.usage.cost_microdollars, Some(10));
    assert_eq!(client.budget().unwrap().spent_microdollars(), 10);
}

use connectllm_core::{AttemptOutcome, AttemptReceipt, Measurement, SmartStrategy};
use connectllm_engine::accounting::{AttemptEvent, AttemptSink};
type Events = tokio::sync::mpsc::Receiver<AttemptEvent>;

fn receipt(rx: &mut Events) -> AttemptReceipt {
    let AttemptEvent::Receipt(r) = rx.try_recv().unwrap() else {
        panic!("expected receipt")
    };
    r
}

async fn approve(rx: &mut Events) {
    let Some(AttemptEvent::Admit { reply, .. }) = rx.recv().await else {
        panic!("expected admission")
    };
    reply.send(true).unwrap();
}

fn tracked(mock: Arc<Mock>, cap: Option<u64>) -> (Client, Events) {
    let (sink, rx) = AttemptSink::channel(10, Duration::from_secs(1));
    (
        Client::builder()
            .with_attempt_sink(sink)
            .with_interceptor(BudgetGuardInterceptor::new(cap))
            .register_endpoint(EndpointEntry::custom("ep", "test").with_chat(mock))
            .build(),
        rx,
    )
}

#[tokio::test]
async fn abandoned_attempts_keep_their_own_usage_and_share_a_ceiling() {
    let cap = reservation_for(100) * 2;
    let (client, mut rx) = tracked(Mock::new(Mode::UsageThenError), Some(cap));
    let ctx = CallContext::pinned("ep", PRICED_MODEL).with_request_id("first");
    let (one, ()) = tokio::join!(
        client.chat_stream(&ctx, priced_request(100)),
        approve(&mut rx)
    );
    let one = one.unwrap();
    let second = ctx.clone().with_request_id("second");
    let (two, ()) = tokio::join!(
        client.chat_stream(&second, priced_request(100)),
        approve(&mut rx)
    );
    let mut two = two.unwrap();
    assert!(matches!(
        client.chat_stream(&ctx, priced_request(100)).await,
        Err(LlmError::QuotaExceeded { .. })
    ));
    assert_eq!(receipt(&mut rx).measurement, Measurement::NeverDispatched);
    two.next().await.unwrap().unwrap();
    two.next().await.unwrap().unwrap();
    drop(two);
    let r = receipt(&mut rx);
    assert_eq!(r.quote.request_id, "second");
    assert_eq!(r.outcome, AttemptOutcome::Dropped);
    assert_eq!(r.measurement, Measurement::Partial);
    assert_eq!(r.provider_microdollars, Some(77));
    assert_eq!(r.usage.output_tokens, 5);
    drop(one);
    let r = receipt(&mut rx);
    assert_eq!(r.quote.request_id, "first");
    // Opening the stream reads past `MessageStart` to the first content, which here is the
    // usage update, so the abandoned attempt has already seen usage.
    assert_eq!(r.measurement, Measurement::Partial);
    assert_eq!(r.provider_microdollars, Some(77));
    assert_eq!(client.budget().unwrap().spent_microdollars(), cap);
}

#[tokio::test]
async fn partial_failure_reprices_and_blocks_unfunded_failover() {
    let (sink, mut rx) = AttemptSink::channel(5, Duration::from_secs(1));
    let second = Mock::new(Mode::PaidStream);
    let client = Client::builder()
        .with_attempt_sink(sink)
        .register_endpoint(
            EndpointEntry::custom("a", "test")
                .with_local(true)
                .with_billing(true)
                .with_chat(Mock::new(Mode::PartialFailure)),
        )
        .register_endpoint(EndpointEntry::custom("b", "test").with_chat(second.clone()))
        .build();
    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_request_id("owner")
        .with_budget_cap_microdollars(reservation_for(100))
        .with_fallback_chain(vec![
            ("a".into(), PRICED_MODEL.into()),
            ("b".into(), "gpt-5.4-mini".into()),
        ]);
    let (result, ()) = tokio::join!(
        client.chat_stream(&ctx, priced_request(100)),
        approve(&mut rx)
    );
    assert!(matches!(result, Err(LlmError::QuotaExceeded { .. })));
    let a = receipt(&mut rx);
    let b = receipt(&mut rx);
    assert_eq!(a.provider_request_id.as_deref(), Some("upstream"));
    assert!(a.usage.missing_input && !a.usage.missing_output && a.usage.reported);
    assert_eq!(
        (
            a.usage.output_tokens,
            a.usage.cache_write_5m_tokens,
            a.usage.cache_write_1h_tokens
        ),
        (0, Some(1), Some(1))
    );
    assert_eq!(a.measurement, Measurement::Partial);
    assert_eq!(b.measurement, Measurement::NeverDispatched);
    assert_ne!(a.quote.attempt_id, b.quote.attempt_id);
    assert_eq!(a.quote.request_id, b.quote.request_id);
    assert_ne!(a.quote.pricing, b.quote.pricing);
    assert_eq!(b.quote.remaining_microdollars, Some(0));
    assert_eq!(second.calls(), 0);
}

#[tokio::test]
async fn drop_before_first_byte_and_cancel_before_admission() {
    let mock = Mock::new(Mode::Pending);
    let (client, mut rx) = tracked(mock.clone(), None);
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    {
        let mut call = Box::pin(client.chat_stream(&ctx, priced_request(10)));
        assert!(futures_util::poll!(&mut call).is_pending());
        approve(&mut rx).await;
        assert!(futures_util::poll!(&mut call).is_pending());
    }
    assert_eq!(receipt(&mut rx).measurement, Measurement::Unknown);
    let mut call = Box::pin(client.chat_stream(&ctx, priced_request(10)));
    assert!(futures_util::poll!(&mut call).is_pending());
    let Some(AttemptEvent::Admit { reply, .. }) = rx.recv().await else {
        panic!()
    };
    ctx.cancel.cancel();
    assert!(matches!(call.await, Err(LlmError::Cancelled)));
    assert!(reply.send(true).is_err());
    let r = receipt(&mut rx);
    assert_eq!(r.measurement, Measurement::NeverDispatched);
    assert_eq!(r.outcome, AttemptOutcome::Cancelled);
    assert_eq!(mock.calls(), 1);
}

#[cfg(feature = "openai")]
mod common;

#[cfg(feature = "openai")]
#[tokio::test]
async fn auth_refresh_and_retry_each_require_fresh_admission() {
    use common::{MockHttpServer, MockResp};
    use serde_json::json;
    let server = MockHttpServer::start(|_, idx| {
        let mut response = match idx {
            0 => MockResp::json(401, json!({})),
            1 => MockResp::json(503, json!({})),
            _ => MockResp::json(
                200,
                json!({
                    "model":PRICED_MODEL,"choices":[{"message":{"role":"assistant","content":"private"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":0,"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":7}}
                }),
            ),
        };
        response
            .headers
            .push(("x-request-id".into(), format!("provider-{idx}")));
        response
    });
    let (sink, mut rx) = AttemptSink::channel(8, Duration::from_secs(2));
    let client = Client::builder()
        .with_attempt_sink(sink)
        .with_openai_chat(
            "ep",
            &server.base_url,
            Arc::new(connectllm_engine::auth::NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let ctx = CallContext::pinned("ep", PRICED_MODEL).with_request_id("owner");
    let (result, (a, b)) = tokio::join!(client.chat(&ctx, priced_request(100)), async {
        approve(&mut rx).await;
        let Some(AttemptEvent::Receipt(a)) = rx.recv().await else {
            panic!()
        };
        approve(&mut rx).await;
        let Some(AttemptEvent::Receipt(b)) = rx.recv().await else {
            panic!()
        };
        approve(&mut rx).await;
        (a, b)
    });
    result.unwrap();
    let c = receipt(&mut rx);
    assert_eq!(server.requests.lock().unwrap().len(), 3);
    assert_ne!(a.quote.attempt_id, b.quote.attempt_id);
    assert_ne!(b.quote.attempt_id, c.quote.attempt_id);
    for (idx, r) in [&a, &b, &c].into_iter().enumerate() {
        assert_eq!(
            r.provider_request_id.as_ref().unwrap(),
            &format!("provider-{idx}")
        );
        assert!(!serde_json::to_string(r).unwrap().contains("private"));
    }
    assert_eq!(c.usage.reasoning_tokens, Some(7));
    assert_eq!(c.usage.output_tokens, 8);
    assert!(c.usage.reported && !c.usage.missing_input);
    assert_eq!(c.provider_microdollars, None);
    assert_eq!(
        c.estimated_microdollars,
        Some(usage(8, None).estimate_cost_microdollars(c.quote.pricing.as_ref().unwrap()))
    );
}

#[tokio::test(start_paused = true)]
async fn closed_rejected_or_slow_sink_never_dispatches() {
    let mock = Mock::new(Mode::PaidStream);
    let (client, mut rx) = tracked(mock.clone(), None);
    let ctx = CallContext::pinned("ep", PRICED_MODEL);
    let (result, ()) = tokio::join!(client.chat(&ctx, priced_request(10)), async {
        let Some(AttemptEvent::Admit { reply, .. }) = rx.recv().await else {
            panic!()
        };
        reply.send(false).unwrap();
    });
    assert!(matches!(result, Err(LlmError::QuotaExceeded { .. })));
    assert_eq!(receipt(&mut rx).outcome, AttemptOutcome::Rejected);
    assert!(client.chat(&ctx, priced_request(10)).await.is_err());
    let AttemptEvent::Admit { reply, .. } = rx.try_recv().unwrap() else {
        panic!()
    };
    assert!(reply.send(true).is_err());
    assert_eq!(receipt(&mut rx).measurement, Measurement::NeverDispatched);
    drop(rx);
    assert!(client.chat(&ctx, priced_request(10)).await.is_err());
    assert_eq!(mock.calls(), 0);
    assert_eq!(client.budget().unwrap().reserved_microdollars(), 0);
}

#[tokio::test(start_paused = true)]
async fn idle_stream_gets_one_receipt_on_cancellation_or_deadline() {
    for outcome in [AttemptOutcome::Cancelled, AttemptOutcome::Deadline] {
        let (client, mut rx) = tracked(Mock::new(Mode::StalledStream), None);
        let ctx = CallContext::pinned("ep", PRICED_MODEL)
            .with_deadline(tokio::time::Instant::now().into_std() + Duration::from_secs(10));
        let (stream, ()) = tokio::join!(
            client.chat_stream(&ctx, priced_request(10)),
            approve(&mut rx)
        );
        let stream = stream.unwrap();
        if outcome == AttemptOutcome::Cancelled {
            ctx.cancel.cancel();
        }
        let Some(AttemptEvent::Receipt(r)) =
            tokio::time::timeout(Duration::from_secs(11), rx.recv())
                .await
                .unwrap()
        else {
            panic!()
        };
        assert_eq!(r.outcome, outcome);
        drop(stream);
        assert!(rx.try_recv().is_err());
    }
}
