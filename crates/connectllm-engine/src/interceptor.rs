//! Middleware around chat calls: cancellation, retries, concurrency limits, budgets and
//! tracing.
//!
//! An [`Interceptor`] sees each chat call (unary and streaming) before the client routes it,
//! and hands it on with [`Next`]. Register interceptors with
//! [`ClientBuilder::with_interceptor`](crate::ClientBuilder::with_interceptor); the built-in
//! kinds take fixed places in the chain whatever order they are added in. Interceptors wrap
//! chat only: embeddings, rerank, token counting and batch calls go through the client's own
//! budget and concurrency checks instead.

use connectllm_core::{
    BillingMode, BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse,
    ErrorDisposition, LlmError, ModelPricing, StreamEvent, Usage,
};
use futures_util::StreamExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;

/// Most events read ahead of the first content by [`peek_to_first_content`].
const MAX_PEEKED_EVENTS: usize = 16;

/// How long [`peek_to_first_content`] waits for content once it has seen only preamble. An
/// error that follows `MessageStart` arrives at once, so a quiet stream is committed to the
/// caller after this grace period rather than holding back its `MessageStart` for as long as
/// the model takes to produce a first token.
const PREAMBLE_GRACE: Duration = Duration::from_secs(1);

/// Whether `event` carries nothing a caller would see or pay for, so a stream that fails
/// after only such events can still be retried or failed over. A `UsageUpdate` is not
/// preamble: it means the provider has already counted tokens, and the attempt accounting
/// must see the failure as a partial one.
pub(crate) fn is_preamble(event: &StreamEvent) -> bool {
    matches!(
        event,
        StreamEvent::MessageStart { .. } | StreamEvent::ReasoningStart { .. }
    )
}

/// Reads `inner` up to and including its first content-bearing event, so an error that
/// follows only `MessageStart` and similar preamble (Anthropic `overloaded_error` after
/// `message_start`, a Bedrock `throttlingException` after `messageStart`) is returned as an
/// error before anything reaches the caller. On success the events read are returned in order
/// for replay ahead of the rest of the stream.
pub(crate) async fn peek_to_first_content(
    ctx: &CallContext,
    mut inner: BoxStream<'static, Result<StreamEvent, LlmError>>,
) -> Result<
    (
        Vec<StreamEvent>,
        BoxStream<'static, Result<StreamEvent, LlmError>>,
    ),
    LlmError,
> {
    let mut peeked = Vec::new();
    while peeked.len() < MAX_PEEKED_EVENTS {
        let quiet = !peeked.is_empty();
        let next = async {
            if quiet {
                // Preamble only so far: a quiet stream is committed after the grace period.
                tokio::time::timeout(PREAMBLE_GRACE, inner.next())
                    .await
                    .ok()
            } else {
                Some(inner.next().await)
            }
        };
        let item = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(LlmError::Cancelled),
            item = next => item,
        };
        let Some(item) = item else { break };
        match item {
            Some(Err(err)) => return Err(err),
            Some(Ok(event)) => {
                let done = !is_preamble(&event);
                peeked.push(event);
                if done {
                    break;
                }
            }
            None => break,
        }
    }
    Ok((peeked, inner))
}

static JITTER_SEQ: AtomicU64 = AtomicU64::new(1);

tokio::task_local! {
    /// Upstream calls made under the innermost [`RetryInterceptor`], counted by the router,
    /// so retry rounds and endpoint failover share one attempt budget instead of multiplying.
    static UPSTREAM_ATTEMPTS: (Arc<AtomicU32>, u32);
}

/// Acquire the attempt before dispatch, including each failover within a round.
#[allow(deprecated)] // fetch_update supports the Rust 1.89 MSRV.
pub(crate) fn note_upstream_attempt() -> bool {
    UPSTREAM_ATTEMPTS
        .try_with(|(counter, limit)| {
            counter
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                    (n < *limit).then(|| n + 1)
                })
                .is_ok()
        })
        .unwrap_or(true)
}

fn attempt_budget(limit: u32) -> (Arc<AtomicU32>, u32) {
    let limit = limit.max(1);
    UPSTREAM_ATTEMPTS
        .try_with(|(counter, outer)| (counter.clone(), limit.min(*outer)))
        .unwrap_or_else(|_| (Arc::new(AtomicU32::new(0)), limit))
}

/// The rest of the interceptor chain after the current interceptor, ending in the model that
/// makes the call. An interceptor calls [`run_chat`](Self::run_chat) or
/// [`run_chat_stream`](Self::run_chat_stream) once to continue the call, or not at all to
/// short-circuit it.
pub struct Next<'a> {
    interceptors: &'a [Arc<dyn Interceptor>],
    terminal: &'a dyn ChatModel,
}

impl<'a> Next<'a> {
    /// A chain that runs `interceptors` in order and then `terminal`. Use it to drive an
    /// interceptor directly, for example in a test.
    pub fn new(interceptors: &'a [Arc<dyn Interceptor>], terminal: &'a dyn ChatModel) -> Self {
        Self {
            interceptors,
            terminal,
        }
    }

    /// Runs the next interceptor's [`Interceptor::intercept_chat`], or the terminal model's
    /// `chat` when none is left.
    pub fn run_chat(
        self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        match self.interceptors.split_first() {
            Some((head, tail)) => head.intercept_chat(
                ctx,
                req,
                Next {
                    interceptors: tail,
                    terminal: self.terminal,
                },
            ),
            None => self.terminal.chat(ctx, req),
        }
    }

    /// Runs the next interceptor's [`Interceptor::intercept_chat_stream`], or the terminal
    /// model's `chat_stream` when none is left.
    pub fn run_chat_stream(
        self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        match self.interceptors.split_first() {
            Some((head, tail)) => head.intercept_chat_stream(
                ctx,
                req,
                Next {
                    interceptors: tail,
                    terminal: self.terminal,
                },
            ),
            None => self.terminal.chat_stream(ctx, req),
        }
    }
}

/// Middleware that wraps every chat call made through a [`Client`](crate::Client).
///
/// Each method receives the call and the rest of the chain as `next`, and returns the
/// response, possibly after changing the request, the response or the stream.
pub trait Interceptor: Send + Sync {
    /// Handles a unary chat call. Call `next.run_chat(ctx, req)` to continue it.
    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>>;

    /// Handles a streaming chat call. Call `next.run_chat_stream(ctx, req)` to continue it;
    /// wrap the returned stream to observe or change its events.
    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>;

    /// Lets `ClientBuilder` recognise the built-in interceptors behind `Arc<dyn Interceptor>`
    /// and put them in their fixed place in the chain. Custom interceptors keep the default.
    #[doc(hidden)]
    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

impl<I: Interceptor + ?Sized> Interceptor for Arc<I> {
    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        (**self).intercept_chat(ctx, req, next)
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        (**self).intercept_chat_stream(ctx, req, next)
    }

    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        (**self).as_builtin()
    }
}

/// Fails a call with [`LlmError::Cancelled`] as soon as its context's cancellation token
/// fires: before it starts, while it waits, or mid-stream, where the stream yields
/// `Cancelled` and ends.
#[derive(Debug, Default, Clone)]
pub struct CancellationInterceptor;

impl Interceptor for CancellationInterceptor {
    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => Err(LlmError::Cancelled),
                res = next.run_chat(ctx, req) => res,
            }
        })
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            let mut inner = tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => return Err(LlmError::Cancelled),
                res = next.run_chat_stream(ctx, req) => res?,
            };
            let cancel = ctx.cancel.clone();
            let stream = async_stream::stream! {
                loop {
                    let item = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            yield Err(LlmError::Cancelled);
                            break;
                        }
                        ev = inner.next() => ev,
                    };
                    match item {
                        Some(ev) => yield ev,
                        None => break,
                    }
                }
            };
            Ok(Box::pin(stream) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

/// Settings for [`RetryInterceptor`]. The default is 3 attempts, 250 ms base backoff, 10 s
/// maximum backoff, with jitter.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RetryPolicy {
    /// Most upstream calls per chat call, counting the first and every endpoint tried by
    /// failover. `0` is treated as `1`.
    pub max_attempts: u32,
    /// Wait before the second round; each later round doubles it, up to `max_backoff`.
    pub base_backoff: Duration,
    /// Longest wait between rounds. A provider Retry-After hint longer than this returns the
    /// error instead of waiting.
    pub max_backoff: Duration,
    /// Scales each computed backoff by a random factor between 0.5 and 1.0. Retry-After hints
    /// are honoured exactly, without jitter.
    pub jitter: bool,
}

impl RetryPolicy {
    /// Sets [`max_attempts`](Self::max_attempts).
    #[must_use]
    pub fn with_max_attempts(mut self, max_attempts: u32) -> Self {
        self.max_attempts = max_attempts;
        self
    }

    /// Sets [`base_backoff`](Self::base_backoff).
    #[must_use]
    pub fn with_base_backoff(mut self, base_backoff: Duration) -> Self {
        self.base_backoff = base_backoff;
        self
    }

    /// Sets [`max_backoff`](Self::max_backoff).
    #[must_use]
    pub fn with_max_backoff(mut self, max_backoff: Duration) -> Self {
        self.max_backoff = max_backoff;
        self
    }

    /// Sets [`jitter`](Self::jitter).
    #[must_use]
    pub fn with_jitter(mut self, jitter: bool) -> Self {
        self.jitter = jitter;
        self
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_backoff: Duration::from_millis(250),
            max_backoff: Duration::from_secs(10),
            jitter: true,
        }
    }
}

/// Retries transient and rate-limited errors ([`ErrorDisposition::RetryAfter`]).
///
/// - Retries and the client's endpoint failover share one budget: a new round starts only
///   while fewer than `max_attempts` upstream calls have been made, so a failover round over
///   several endpoints is not repeated `max_attempts` times.
/// - A Retry-After hint is honoured exactly; a hint longer than `max_backoff` returns the
///   error instead of retrying early.
/// - Auth errors are not retried here: the HTTP transport already refreshes credentials and
///   retries once on 401.
/// - For streaming calls, retries only before the first [`StreamEvent`] is yielded.
#[derive(Debug, Clone)]
pub struct RetryInterceptor {
    /// The attempt budget and backoff settings.
    pub policy: RetryPolicy,
}

impl RetryInterceptor {
    /// A retry stage with `policy`. [`RetryInterceptor::default`] uses
    /// [`RetryPolicy::default`].
    pub fn new(policy: RetryPolicy) -> Self {
        Self { policy }
    }

    fn compute_backoff(&self, attempt: u32, suggested: Option<Duration>) -> Duration {
        let factor = 1u32
            .checked_shl(attempt.saturating_sub(1))
            .unwrap_or(u32::MAX);
        let exp = self
            .policy
            .base_backoff
            .checked_mul(factor)
            .unwrap_or(self.policy.max_backoff);
        let base = suggested.unwrap_or(exp).min(self.policy.max_backoff);
        if suggested.is_none() && self.policy.jitter && !base.is_zero() {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos() as u64)
                .unwrap_or(0);
            let entropy = nanos
                ^ JITTER_SEQ
                    .fetch_add(1, Ordering::Relaxed)
                    .wrapping_mul(0x9E37_79B9);
            // Full-band 0.5x..=1.0x jitter to avoid thundering herds.
            let scale_permille = 500 + (entropy % 501);
            let jittered_ms = ((base.as_millis() as u64).saturating_mul(scale_permille)) / 1000;
            Duration::from_millis(jittered_ms.max(1))
        } else {
            base
        }
    }

    /// The wait before the next round, or `None` when `err` must be returned: it is not
    /// retryable, the attempt budget is spent, or the server asked for a longer wait than
    /// `max_backoff`.
    fn retry_delay(&self, round: u32, upstream_attempts: u32, err: &LlmError) -> Option<Duration> {
        if !crate::accounting::enabled() && err.provenance().is_some_and(|p| p.usage.is_some()) {
            return None;
        }
        let ErrorDisposition::RetryAfter(hint) = err.disposition() else {
            return None;
        };
        let used = upstream_attempts.max(round);
        if used >= self.policy.max_attempts.max(1) {
            return None;
        }
        if hint.is_some_and(|wait| wait > self.policy.max_backoff) {
            return None;
        }
        Some(self.compute_backoff(round, hint))
    }

    /// Sleeps for `backoff`, returning `Cancelled` if the call is cancelled first.
    async fn wait(ctx: &CallContext, backoff: Duration) -> Result<(), LlmError> {
        if backoff.is_zero() {
            return Ok(());
        }
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(LlmError::Cancelled),
            _ = tokio::time::sleep(backoff) => Ok(()),
        }
    }
}

impl Default for RetryInterceptor {
    fn default() -> Self {
        Self::new(RetryPolicy::default())
    }
}

impl Interceptor for RetryInterceptor {
    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let (upstream, limit) = attempt_budget(self.policy.max_attempts);
            let mut round: u32 = 0;

            loop {
                round += 1;
                let tail_next = Next {
                    interceptors: next.interceptors,
                    terminal: next.terminal,
                };

                let result = UPSTREAM_ATTEMPTS
                    .scope(
                        (upstream.clone(), limit),
                        tail_next.run_chat(ctx, req.clone()),
                    )
                    .await;
                let used = upstream.load(Ordering::Relaxed);

                match result {
                    Ok(mut resp) => {
                        resp.meta.attempt_count = used.max(round);
                        return Ok(resp);
                    }
                    Err(err) => {
                        let Some(backoff) = self.retry_delay(round, used, &err) else {
                            return Err(err);
                        };
                        tracing::debug!(round, backoff_ms = backoff.as_millis(), error = %err, "retrying chat");
                        if !ctx.allow_retries
                            || ctx.deadline.is_some_and(|d| {
                                d.saturating_duration_since(std::time::Instant::now()) <= backoff
                            })
                        {
                            return Err(err);
                        }
                        Self::wait(ctx, backoff).await?;
                    }
                }
            }
        })
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let (upstream, limit) = attempt_budget(self.policy.max_attempts);
            let mut round: u32 = 0;

            loop {
                round += 1;
                let tail_next = Next {
                    interceptors: next.interceptors,
                    terminal: next.terminal,
                };

                let attempt = UPSTREAM_ATTEMPTS
                    .scope((upstream.clone(), limit), async {
                        let inner = tail_next.run_chat_stream(ctx, req.clone()).await?;
                        // Read past the preamble to the first content so a failure before
                        // any content can be retried without duplicating output once
                        // streaming has begun.
                        peek_to_first_content(ctx, inner).await
                    })
                    .await;
                let used_now = upstream.load(Ordering::Relaxed);

                let used = used_now.max(round);
                match attempt {
                    Ok((peeked, mut inner)) => {
                        let out = async_stream::stream! {
                            for mut ev in peeked {
                                if let StreamEvent::MessageEnd { meta, .. } = &mut ev {
                                    meta.attempt_count = used;
                                }
                                yield Ok(ev);
                            }
                            while let Some(mut ev) = inner.next().await {
                                if let Ok(StreamEvent::MessageEnd { meta, .. }) = &mut ev {
                                    meta.attempt_count = used;
                                }
                                yield ev;
                            }
                        };
                        return Ok(
                            Box::pin(out) as BoxStream<'static, Result<StreamEvent, LlmError>>
                        );
                    }
                    Err(LlmError::Cancelled) => return Err(LlmError::Cancelled),
                    Err(err) => {
                        let Some(backoff) = self.retry_delay(round, used, &err) else {
                            return Err(err);
                        };
                        tracing::debug!(round, backoff_ms = backoff.as_millis(), error = %err, "retrying chat stream");
                        if !ctx.allow_retries
                            || ctx.deadline.is_some_and(|d| {
                                d.saturating_duration_since(std::time::Instant::now()) <= backoff
                            })
                        {
                            return Err(err);
                        }
                        Self::wait(ctx, backoff).await?;
                    }
                }
            }
        })
    }
}

/// Limits how many chat calls run at once. Further calls wait for a slot; a streaming call
/// holds its slot until the stream is dropped or ends. Clones share the same slots.
#[derive(Debug, Clone)]
pub struct ConcurrencyLimitInterceptor {
    permits: Arc<Semaphore>,
}

impl ConcurrencyLimitInterceptor {
    /// Allows `max_concurrent` calls at once; `0` is treated as `1`.
    pub fn new(max_concurrent: usize) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(max_concurrent.max(1))),
        }
    }

    /// Waits for a slot, or returns `Cancelled` if the call is cancelled first.
    pub(crate) async fn acquire(
        &self,
        ctx: &CallContext,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, LlmError> {
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(LlmError::Cancelled),
            res = self.permits.clone().acquire_owned() => res.map_err(|err| LlmError::transient(format!("concurrency semaphore closed: {err}"))),
        }
    }
}

impl Interceptor for ConcurrencyLimitInterceptor {
    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let _permit = self.acquire(ctx).await?;
            next.run_chat(ctx, req).await
        })
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let permit = self.acquire(ctx).await?;
            let mut inner = next.run_chat_stream(ctx, req).await?;
            let wrapped = async_stream::stream! {
                let _held = permit;
                while let Some(ev) = inner.next().await {
                    yield ev;
                }
            };
            Ok(Box::pin(wrapped) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

/// How the budget guard prices one call.
#[derive(Debug, Clone)]
pub(crate) enum CallPrice {
    /// Local or otherwise free: nothing to reserve.
    Free,
    Priced(ModelPricing),
    /// No price is known for at least one possible target.
    Unknown,
}

/// The most a call can cost: its price and the token counts to reserve for.
#[derive(Debug, Clone)]
pub(crate) struct BudgetQuote {
    /// The list price, unchanged: reservations bound it with [`Self::upper_pricing`].
    pub(crate) price: CallPrice,
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
    /// The speed, service tier and inference geography the request asks for, which select
    /// price multipliers.
    pub(crate) speed: Option<String>,
    pub(crate) service_tier: Option<String>,
    pub(crate) inference_geo: Option<String>,
    /// How many times the request may run the model in one call: once, plus a compaction
    /// pass before it and each server-side fallback after a refusal.
    pub(crate) attempts: u64,
    /// The prices of other models that may serve the call (named refusal fallbacks), so the
    /// bound covers the dearest of them.
    pub(crate) alternates: Vec<ModelPricing>,
}

impl BudgetQuote {
    /// A quote for `input_tokens` in and `output_tokens` out at `price`, in the provider's
    /// default mode.
    pub(crate) fn new(price: CallPrice, input_tokens: u64, output_tokens: u64) -> Self {
        Self {
            price,
            input_tokens,
            output_tokens,
            speed: None,
            service_tier: None,
            inference_geo: None,
            attempts: 1,
            alternates: Vec::new(),
        }
    }

    /// Prices the quote in the mode `req` asks for, for every model run it may make.
    pub(crate) fn for_request(mut self, req: &ChatRequest) -> Self {
        self.speed.clone_from(&req.speed);
        self.service_tier.clone_from(&req.service_tier);
        self.inference_geo.clone_from(&req.inference_geo);
        self.attempts = req.max_model_runs();
        self
    }

    /// Adds `pricing` as a model that may serve the call in place of the requested one.
    pub(crate) fn with_alternate(mut self, pricing: ModelPricing) -> Self {
        self.alternates.push(pricing);
        self
    }

    fn mode(&self) -> BillingMode<'_> {
        let mut mode = BillingMode::default();
        mode.speed = self.speed.as_deref();
        mode.service_tier = self.service_tier.as_deref();
        mode.inference_geo = self.inference_geo.as_deref();
        mode
    }

    /// Flat rates bounding this call's cost at `pricing`: every long-context tier the input
    /// estimate could reach, the dearest cache rate, and the requested mode's multipliers.
    pub(crate) fn upper_pricing(&self, pricing: &ModelPricing) -> ModelPricing {
        pricing.upper_bound(self.input_tokens, self.mode())
    }

    /// The most this call can cost at `pricing` (or at a dearer alternate), counting every
    /// model run the request may make.
    pub(crate) fn upper_amount(&self, pricing: &ModelPricing) -> u64 {
        let mut usage = Usage::default();
        usage.input_tokens = self.input_tokens;
        usage.output_tokens = self.output_tokens;
        std::iter::once(pricing)
            .chain(&self.alternates)
            .map(|p| usage.estimate_cost_microdollars(&self.upper_pricing(p)))
            .max()
            .unwrap_or_default()
            .saturating_mul(self.attempts.max(1))
    }

    /// Fills the mode `usage` does not report with the requested one, for estimating the cost
    /// of a call that ended without a final usage report.
    pub(crate) fn assume_mode(&self, usage: &mut Usage) {
        for (slot, requested) in [
            (&mut usage.speed, &self.speed),
            (&mut usage.service_tier, &self.service_tier),
            (&mut usage.inference_geo, &self.inference_geo),
        ] {
            if slot.is_none() {
                slot.clone_from(requested);
            }
        }
    }
}

/// Output tokens reserved for a chat call when neither the request nor the catalog gives a
/// maximum. Set `ChatRequest::max_output_tokens` to reserve less.
pub const DEFAULT_RESERVED_OUTPUT_TOKENS: u64 = 4_096;

pub(crate) type ChatPricer =
    Arc<dyn Fn(&CallContext, &ChatRequest) -> Result<BudgetQuote, LlmError> + Send + Sync>;

#[derive(Debug, Default)]
struct BudgetLedger {
    /// Settled spend plus every open reservation.
    committed: AtomicU64,
    /// Settled spend only.
    settled: AtomicU64,
}

/// Atomically replaces the counter with `f(current)` unless `f` returns `None`. Returns the
/// value it saw last. (A hand-written loop: `fetch_update` is deprecated on new toolchains and
/// its replacement is newer than the MSRV.)
fn update_if(counter: &AtomicU64, f: impl Fn(u64) -> Option<u64>) -> Result<u64, u64> {
    let mut current = counter.load(Ordering::SeqCst);
    loop {
        let next = f(current).ok_or(current)?;
        match counter.compare_exchange_weak(current, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(previous) => return Ok(previous),
            Err(actual) => current = actual,
        }
    }
}

fn saturating_update(counter: &AtomicU64, f: impl Fn(u64) -> u64) {
    let _ = update_if(counter, |v| Some(f(v)));
}

/// Fixed-point microdollar budget guard and cumulative spend tracker.
///
/// Before a call it reserves the most the call can cost (estimated input tokens and the
/// maximum output at [`ModelPricing::upper_bound`]: the dearest input-side rate, any
/// long-context tier the estimate could reach, and the multipliers for the speed, service tier
/// and inference geography the request asks for) and fails with `QuotaExceeded` if that
/// would take committed spend over the global cap, or if the call alone could exceed the
/// context's [`CallContext::budget_cap_microdollars`]. The reservation is settled to the real
/// cost when the call ends; a stream that is dropped, cancelled or fails is settled with the
/// usage seen so far. VCR replays cost nothing.
///
/// With any cap set, a call whose price is unknown fails closed with `InvalidRequest`, unless
/// [`with_fallback_price`](Self::with_fallback_price) gives a price to assume. Clones share
/// the same ledger.
#[derive(Clone)]
pub struct BudgetGuardInterceptor {
    ledger: Arc<BudgetLedger>,
    global_cap_microdollars: Option<u64>,
    fallback_price: Option<ModelPricing>,
    pricer: Option<ChatPricer>,
}

impl std::fmt::Debug for BudgetGuardInterceptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BudgetGuardInterceptor")
            .field("spent_microdollars", &self.spent_microdollars())
            .field("reserved_microdollars", &self.reserved_microdollars())
            .field("global_cap_microdollars", &self.global_cap_microdollars)
            .field("fallback_price", &self.fallback_price)
            .finish_non_exhaustive()
    }
}

impl BudgetGuardInterceptor {
    /// A guard with a total cap of `global_cap_microdollars` (1e-6 USD) across all calls, or
    /// no total cap when `None`; per-call caps from the context still apply.
    pub fn new(global_cap_microdollars: Option<u64>) -> Self {
        Self {
            ledger: Arc::new(BudgetLedger::default()),
            global_cap_microdollars,
            fallback_price: None,
            pricer: None,
        }
    }

    /// The price to assume for a call whose model has no known price. Without it, a call
    /// with an unknown price fails closed whenever a cap applies.
    pub fn with_fallback_price(mut self, pricing: ModelPricing) -> Self {
        self.fallback_price = Some(pricing);
        self
    }

    /// Spend of finished calls, in microdollars.
    pub fn spent_microdollars(&self) -> u64 {
        self.ledger.settled.load(Ordering::SeqCst)
    }

    /// Spend reserved by calls still in flight, in microdollars.
    pub fn reserved_microdollars(&self) -> u64 {
        self.ledger
            .committed
            .load(Ordering::SeqCst)
            .saturating_sub(self.spent_microdollars())
    }

    pub(crate) fn has_cap(&self) -> bool {
        self.global_cap_microdollars.is_some()
    }

    pub(crate) fn with_chat_pricer(&self, pricer: ChatPricer) -> Self {
        Self {
            pricer: Some(pricer),
            ..self.clone()
        }
    }
    pub(crate) fn fallback(&self) -> Option<ModelPricing> {
        self.fallback_price.clone()
    }

    fn chat_quote(&self, ctx: &CallContext, req: &ChatRequest) -> Result<BudgetQuote, LlmError> {
        match self.pricer.as_ref() {
            Some(pricer) => pricer(ctx, req),
            None => Ok(BudgetQuote::new(
                CallPrice::Unknown,
                crate::client::estimate_chat_tokens(req),
                req.max_output_tokens
                    .map_or(DEFAULT_RESERVED_OUTPUT_TOKENS, u64::from),
            )
            .for_request(req)),
        }
    }

    /// Reserves the most `quote` can cost against the caps.
    pub(crate) fn reserve(
        &self,
        ctx: &CallContext,
        quote: &BudgetQuote,
    ) -> Result<Reservation, LlmError> {
        let capped =
            self.global_cap_microdollars.is_some() || ctx.budget_cap_microdollars.is_some();
        let pricing = match &quote.price {
            CallPrice::Free => None,
            CallPrice::Priced(pricing) => Some(pricing.clone()),
            CallPrice::Unknown => match &self.fallback_price {
                Some(pricing) => Some(pricing.clone()),
                None if capped => {
                    return Err(LlmError::invalid_request(
                        "no price is known for this call and a budget cap is set, so it \
                              is refused; add the model's pricing to the catalog or set \
                              BudgetGuardInterceptor::with_fallback_price",
                    ));
                }
                None => None,
            },
        };
        let amount = pricing
            .as_ref()
            .map_or(0, |pricing| quote.upper_amount(pricing));

        if let Some(call_cap) = ctx.budget_cap_microdollars
            && amount > call_cap
        {
            return Err(LlmError::budget_exceeded(format!(
                "this call is estimated at {amount} microdollars, over its cap of \
                         {call_cap}"
            )));
        }
        match self.global_cap_microdollars {
            Some(cap) => {
                update_if(&self.ledger.committed, |committed| {
                    committed.checked_add(amount).filter(|next| *next <= cap)
                })
                .map_err(|committed| {
                    LlmError::budget_exceeded(format!(
                        "global budget exhausted ({committed} committed + up to {amount} for \
                             this call > {cap} microdollars)"
                    ))
                })?;
            }
            None => saturating_update(&self.ledger.committed, |c| c.saturating_add(amount)),
        }
        Ok(Reservation {
            ledger: self.ledger.clone(),
            reserved: amount,
            pricing,
            done: false,
        })
    }
}

/// An open budget reservation. Settling replaces it with the final charge; dropping it unsettled
/// settles at zero.
pub(crate) struct Reservation {
    ledger: Arc<BudgetLedger>,
    reserved: u64,
    pricing: Option<ModelPricing>,
    done: bool,
}

impl Reservation {
    pub(crate) fn reserved(&self) -> u64 {
        self.reserved
    }

    /// The cost of `usage`: the provider-reported cost, else priced at the reserved price.
    pub(crate) fn cost_of(&self, usage: &Usage) -> u64 {
        usage.cost_microdollars.unwrap_or_else(|| {
            self.pricing
                .as_ref()
                .map_or(0, |pricing| usage.estimate_cost_microdollars(pricing))
        })
    }

    pub(crate) fn settle(mut self, actual: u64) {
        self.finish(actual);
    }

    fn finish(&mut self, actual: u64) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        let reserved = self.reserved;
        saturating_update(&self.ledger.committed, |c| {
            c.saturating_sub(reserved).saturating_add(actual)
        });
        saturating_update(&self.ledger.settled, |s| s.saturating_add(actual));
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.finish(0);
    }
}

/// Tracks what a stream has used so far, so it can be settled when it ends early.
struct StreamSpend {
    reservation: Reservation,
    quote: BudgetQuote,
    input_tokens: u64,
    last_usage: Option<Usage>,
    output_chars: u64,
    started: bool,
}

impl StreamSpend {
    fn observe(&mut self, event: &StreamEvent) {
        self.started = true;
        if let StreamEvent::UsageUpdate { usage } = event {
            self.last_usage = Some(usage.clone());
        }
        self.output_chars = self.output_chars.saturating_add(event.generated_bytes());
    }

    /// The cost of what was used before the stream stopped: the last usage update, else an
    /// estimate from the prompt and the output seen, else nothing if no event arrived.
    fn partial_cost(&self) -> u64 {
        if !self.started {
            return 0;
        }
        let mut usage = self.last_usage.clone().unwrap_or_default();
        if usage.input_tokens == 0 && (!usage.reported || usage.missing_input) {
            usage.input_tokens = self.input_tokens;
        }
        self.quote.assume_mode(&mut usage);
        usage.output_tokens = usage.output_tokens.max(self.output_chars.div_ceil(4));
        self.reservation.cost_of(&usage)
    }
}

impl Drop for StreamSpend {
    fn drop(&mut self) {
        let cost = self.partial_cost();
        self.reservation.finish(cost);
    }
}

impl Interceptor for BudgetGuardInterceptor {
    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let reservation = self.reserve(ctx, &self.chat_quote(ctx, &req)?)?;
            let resp = match next.run_chat(ctx, req).await {
                Ok(resp) => resp,
                Err(err) => {
                    if let Some(usage) = err.provenance().and_then(|p| p.usage.as_ref()) {
                        let spent = reservation.cost_of(usage);
                        reservation.settle(spent);
                    }
                    return Err(err);
                }
            };
            let cost = if resp.meta.replayed_from_vcr {
                0
            } else {
                reservation.cost_of(&resp.usage)
            };
            reservation.settle(cost);
            Ok(resp)
        })
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let quote = self.chat_quote(ctx, &req)?;
            let reservation = self.reserve(ctx, &quote)?;
            let mut inner = next.run_chat_stream(ctx, req).await?;
            let mut spend = StreamSpend {
                reservation,
                input_tokens: quote.input_tokens,
                quote,
                last_usage: None,
                output_chars: 0,
                started: false,
            };
            let wrapped = async_stream::stream! {
                while let Some(ev) = inner.next().await {
                    match &ev {
                        Ok(StreamEvent::MessageEnd { usage, meta, .. }) => {
                            let cost = if meta.replayed_from_vcr {
                                0
                            } else {
                                spend.reservation.cost_of(usage)
                            };
                            spend.reservation.finish(cost);
                        }
                        Ok(event) => spend.observe(event),
                        Err(_) => {
                            let cost = spend.partial_cost();
                            spend.reservation.finish(cost);
                        }
                    }
                    yield ev;
                }
                drop(spend);
            };
            Ok(Box::pin(wrapped) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

/// Logs one `tracing` event per chat call: `info` on success with the request id, endpoint,
/// model, token counts and latency (time to first event for streams), and `warn` on failure.
/// Prompts, outputs and credentials are never logged.
#[derive(Debug, Default, Clone)]
pub struct TracingInterceptor;

impl Interceptor for TracingInterceptor {
    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let model = req.model.clone();
            let res = next.run_chat(ctx, req).await;
            let elapsed_ms = started.elapsed().as_millis() as u64;
            match &res {
                Ok(resp) => tracing::info!(
                    request_id = ctx.request_id.as_str(),
                    endpoint = resp.meta.resolved_endpoint.as_str(),
                    model = resp.meta.resolved_model.as_str(),
                    input_tokens = resp.usage.input_tokens,
                    output_tokens = resp.usage.output_tokens,
                    elapsed_ms,
                    replayed = resp.meta.replayed_from_vcr,
                    "llm chat completed"
                ),
                Err(err) => tracing::warn!(
                    request_id = ctx.request_id.as_str(),
                    model = model.as_str(),
                    elapsed_ms,
                    error = %err,
                    "llm chat failed"
                ),
            }
            res
        })
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let model = req.model.clone();
            let mut inner = next.run_chat_stream(ctx, req).await?;
            let req_id = ctx.request_id.clone();
            let wrapped = async_stream::stream! {
                let mut ttft_ms = None;
                while let Some(ev) = inner.next().await {
                    if ttft_ms.is_none() && ev.is_ok() {
                        ttft_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    if let Ok(StreamEvent::MessageEnd { usage, meta, .. }) = &ev {
                        tracing::info!(
                            request_id = req_id.as_str(),
                            endpoint = meta.resolved_endpoint.as_str(),
                            model = meta.resolved_model.as_str(),
                            ttft_ms = ttft_ms.unwrap_or(0),
                            total_ms = started.elapsed().as_millis() as u64,
                            input_tokens = usage.input_tokens,
                            output_tokens = usage.output_tokens,
                            "llm stream completed"
                        );
                    } else if let Err(err) = &ev {
                        tracing::warn!(
                            request_id = req_id.as_str(),
                            model = model.as_str(),
                            error = %err,
                            "llm stream failed"
                        );
                    }
                    yield ev;
                }
            };
            Ok(Box::pin(wrapped) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Claude Opus 5.5 style: $4 / $20, writes up to $8, fast mode 2x, US inference 1.1x, and
    /// a made-up 100K-token tier at 2x so the tier path is exercised.
    fn pricing() -> ModelPricing {
        ModelPricing::new(4_000_000, 20_000_000)
            .with_cache_read(200_000)
            .with_cache_write_5m(5_000_000)
            .with_cache_write_1h(8_000_000)
            .with_long_context(100_000, ModelPricing::new(8_000_000, 40_000_000))
            .with_multiplier("speed:fast", 2_000)
            .with_multiplier("geo:us", 1_100)
    }

    #[test]
    fn quotes_reserve_at_the_dearest_reachable_rate_and_requested_mode() {
        let req = ChatRequest::new("m", Vec::new());
        // 1,000 in at the 1h write rate ($8) and 1,000 out at $20.
        let base = BudgetQuote::new(CallPrice::Unknown, 1_000, 1_000).for_request(&req);
        assert_eq!(base.upper_amount(&pricing()), 8_000 + 20_000);
        // An estimate over half the tier threshold could cross it: tier rates.
        let near = BudgetQuote::new(CallPrice::Unknown, 50_001, 1_000).for_request(&req);
        assert_eq!(near.upper_amount(&pricing()), 400_008 + 40_000);
        let below = BudgetQuote::new(CallPrice::Unknown, 50_000, 1_000).for_request(&req);
        assert_eq!(below.upper_amount(&pricing()), 400_000 + 20_000);
        // Fast mode in the US: 2.2x.
        let fast = req.with_speed("fast").with_inference_geo("us");
        let quote = BudgetQuote::new(CallPrice::Unknown, 1_000, 1_000).for_request(&fast);
        assert_eq!(quote.upper_amount(&pricing()), 61_600);
    }

    #[test]
    fn the_per_call_cap_sees_the_requested_mode() {
        let guard = BudgetGuardInterceptor::new(None);
        let req = ChatRequest::new("m", Vec::new()).with_speed("fast");
        let mut quote = BudgetQuote::new(CallPrice::Priced(pricing()), 1_000, 1_000);
        let ctx = CallContext::pinned("ep", "m").with_budget_cap_microdollars(30_000);
        let reservation = guard.reserve(&ctx, &quote).unwrap();
        assert_eq!(reservation.reserved(), 28_000);
        drop(reservation);
        quote = quote.for_request(&req);
        let err = guard.reserve(&ctx, &quote).err().unwrap();
        assert!(matches!(err, LlmError::QuotaExceeded { .. }), "{err:?}");
        // The refusal is ConnectLLM's own, not the provider's account running dry.
        assert!(err.is_budget_refusal(), "{err:?}");
    }

    #[test]
    fn a_global_cap_refusal_is_a_budget_refusal_and_a_provider_quota_error_is_not() {
        let guard = BudgetGuardInterceptor::new(Some(10));
        let quote = BudgetQuote::new(CallPrice::Priced(pricing()), 1_000, 1_000);
        let err = guard
            .reserve(&CallContext::pinned("ep", "m"), &quote)
            .err()
            .unwrap();
        assert!(err.is_budget_refusal(), "{err:?}");
        let provider = LlmError::QuotaExceeded {
            message: "billing".into(),
            provenance: Box::new(connectllm_core::ErrorProvenance::for_endpoint("anthropic")),
        };
        assert!(!provider.is_budget_refusal());
        assert!(!LlmError::Cancelled.is_budget_refusal());
    }

    #[test]
    fn settlement_prices_the_reported_usage_not_the_bound() {
        let guard = BudgetGuardInterceptor::new(None);
        let quote = BudgetQuote::new(CallPrice::Priced(pricing()), 1_000, 1_000);
        let reservation = guard
            .reserve(&CallContext::pinned("ep", "m"), &quote)
            .unwrap();
        let mut usage = Usage::default();
        usage.input_tokens = 1_000;
        usage.output_tokens = 1_000;
        usage.speed = Some("fast".into());
        // List price in fast mode: (1,000 * $4 + 1,000 * $20) * 2.
        assert_eq!(reservation.cost_of(&usage), 48_000);
    }

    #[test]
    fn requested_mode_fills_only_what_the_usage_leaves_out() {
        let req = ChatRequest::new("m", Vec::new())
            .with_speed("fast")
            .with_service_tier("priority");
        let quote = BudgetQuote::new(CallPrice::Unknown, 0, 0).for_request(&req);
        let mut usage = Usage::default();
        usage.service_tier = Some("standard".into());
        quote.assume_mode(&mut usage);
        assert_eq!(usage.speed.as_deref(), Some("fast"));
        assert_eq!(usage.service_tier.as_deref(), Some("standard"));
        assert_eq!(usage.inference_geo, None);
    }
}
