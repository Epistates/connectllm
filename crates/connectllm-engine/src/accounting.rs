//! Bounded admission and terminal receipts for routed chat calls.
use crate::interceptor::{BudgetGuardInterceptor, BudgetQuote, CallPrice, Reservation};
use connectllm_core::{
    AttemptOutcome as Outcome, AttemptQuote, AttemptReceipt, CallContext, CancellationToken,
    LlmError, Measurement, ModelPricing, PriceSource, ResponseMeta, StreamEvent, Usage,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

/// Consume in order. Commit the reservation before replying true. Dropping the reply denies it.
// Receipts carry the full usage once per attempt; boxing them would change the public variant
// shape and allocate per receipt for no measurable gain.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum AttemptEvent {
    Admit {
        quote: AttemptQuote,
        reply: oneshot::Sender<bool>,
    },
    Receipt(AttemptReceipt),
}

/// Cloneable producer. Use a single consumer for all clients sharing a durable budget.
#[derive(Clone)]
pub struct AttemptSink {
    tx: mpsc::Sender<AttemptEvent>,
    timeout: Duration,
}

impl AttemptSink {
    /// Capacity counts queued events plus reserved receipt slots. Requires at least two.
    pub fn channel(capacity: usize, timeout: Duration) -> (Self, mpsc::Receiver<AttemptEvent>) {
        assert!(capacity >= 2);
        let (tx, rx) = mpsc::channel(capacity);
        (Self { tx, timeout }, rx)
    }
}

#[derive(Clone)]
struct Call {
    sink: AttemptSink,
    budget: Arc<BudgetGuardInterceptor>,
    spent: Arc<AtomicU64>,
}

tokio::task_local! {
    // Scope even untracked calls so a nested client cannot inherit the outer ledger.
    static CALL: Option<Call>;
    // An HTTP auth challenge can replace the active attempt inside an adapter call.
    static ACTIVE: std::cell::RefCell<Option<Attempt>>;
}

pub(crate) async fn scope<T>(
    sink: Option<&AttemptSink>,
    budget: Option<&Arc<BudgetGuardInterceptor>>,
    future: impl Future<Output = T>,
) -> T {
    let call = sink.map(|sink| Call {
        sink: sink.clone(),
        budget: budget
            .cloned()
            .unwrap_or_else(|| Arc::new(BudgetGuardInterceptor::new(None))),
        spent: Arc::default(),
    });
    // A client running as another client's adapter reports catalog estimates as costs, so
    // the outer attempt must not treat them as a provider's bill.
    let _ = ACTIVE.try_with(|a| {
        if let Some(outer) = &mut *a.borrow_mut() {
            outer.nested = true;
        }
    });
    // Discovery and other requests outside the inner client's own attempts are not the
    // outer attempt's traffic.
    CALL.scope(call, ACTIVE.scope(std::cell::RefCell::new(None), future))
        .await
}

/// Runs `future` outside any attempt, for credential requests made while signing. A token
/// request is not provider traffic: it must not finish, replace or relabel the active attempt.
pub(crate) async fn detached<T>(future: impl Future<Output = T>) -> T {
    CALL.scope(None, ACTIVE.scope(std::cell::RefCell::new(None), future))
        .await
}

pub(crate) fn enabled() -> bool {
    CALL.try_with(Option::is_some).unwrap_or(false)
}

fn unavailable() -> LlmError {
    LlmError::invalid_request("attempt accounting unavailable or admission timed out")
}

/// What the built-in HTTP transport saw of this attempt's provider requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wire {
    /// No request sent through the transport.
    Idle,
    /// A request was sent and no response status has arrived for it.
    Pending,
    /// Every response so far had a status providers do not bill.
    Rejected,
    /// Some response may have been billed.
    Billable,
}

/// HTTP statuses that mean the provider refused the request without running the model.
///
/// Every 4xx except 408 (the provider timed out reading the request and may already have
/// begun) and 499 (a proxy saw the client close, possibly after work started), plus 503
/// (service unavailable) and 529 (Anthropic overloaded), which reject at admission. Other
/// 5xx (500, 502, 504) can follow model work that was billed.
fn not_billed(status: u16) -> bool {
    matches!(status, 400..=407 | 409..=498 | 503 | 529)
}

pub(crate) struct Attempt {
    slot: Option<mpsc::OwnedPermit<AttemptEvent>>,
    receipt: AttemptReceipt,
    call: Call,
    reservation: Option<Reservation>,
    cancel: CancellationToken,
    deadline: Option<Instant>,
    quote: BudgetQuote,
    generated: u64,
    dispatched: bool,
    /// The adapter sends every provider request through the built-in transport, so the
    /// transport's view of sends and statuses is complete.
    transport: bool,
    wire: Wire,
    /// The adapter is itself a client whose costs may be catalog estimates.
    nested: bool,
    /// Prices a model other than the quoted one that served part of the call (a fallback
    /// model's iteration), so the estimate bills each at its own rates.
    model_prices: Option<ModelPrices>,
}

/// The list price of a model by id, when known.
pub(crate) type ModelPrices = Arc<dyn Fn(&str) -> Option<ModelPricing> + Send + Sync>;

pub(crate) async fn dispatch<T>(
    attempt: Option<Attempt>,
    future: impl Future<Output = T>,
) -> (Option<Attempt>, T) {
    ACTIVE
        .scope(std::cell::RefCell::new(attempt), async {
            let result = future.await;
            (ACTIVE.with(std::cell::RefCell::take), result)
        })
        .await
}

pub(crate) async fn preparing_http(ctx: &CallContext, refresh: bool) -> Result<(), LlmError> {
    let Some(mut attempt) = ACTIVE.try_with(std::cell::RefCell::take).ok().flatten() else {
        return Ok(());
    };
    if refresh {
        attempt.receipt.outcome = Outcome::Failed;
        attempt.finish();
        let q = &attempt.receipt.quote;
        let Some(next) = Attempt::begin(ctx, &q.endpoint, &q.model, attempt.transport, || {
            (q.price_source, attempt.quote.clone())
        })
        .await?
        else {
            return Err(unavailable());
        };
        let prices = attempt.model_prices.take();
        attempt = next;
        attempt.model_prices = prices;
        // The resend goes through this transport even when the adapter is opaque.
        attempt.dispatched = false;
    }
    ACTIVE.with(|a| a.replace(Some(attempt)));
    Ok(())
}

pub(crate) fn http_sent() {
    let _ = ACTIVE.try_with(|a| {
        if let Some(attempt) = &mut *a.borrow_mut() {
            attempt.dispatched = true;
            if attempt.wire != Wire::Billable {
                attempt.wire = Wire::Pending;
            }
        }
    });
}

pub(crate) fn http_response(status: http::StatusCode, headers: &http::HeaderMap) {
    let _ = ACTIVE.try_with(|a| {
        if let Some(attempt) = &mut *a.borrow_mut() {
            attempt.receipt.provider_request_id = crate::transport::extract_request_id(headers);
            if attempt.wire == Wire::Pending {
                attempt.wire = if not_billed(status.as_u16()) {
                    Wire::Rejected
                } else {
                    Wire::Billable
                };
            }
        }
    });
}

// Watch cancellation even if the application keeps an idle stream without polling it.
// The watcher never polls the provider or holds the stream alive.
pub(crate) struct StreamAttempt {
    state: Arc<Mutex<Attempt>>,
    watcher: tokio::task::JoinHandle<()>,
}

impl StreamAttempt {
    pub(crate) fn observe(&self, item: &Result<StreamEvent, LlmError>) {
        let mut attempt = self.state.lock().unwrap();
        match item {
            Ok(event) => attempt.event(event),
            Err(error) => attempt.failure(error),
        }
        if attempt.slot.is_none() {
            self.watcher.abort();
        }
    }
}

impl Drop for StreamAttempt {
    fn drop(&mut self) {
        self.watcher.abort();
    }
}

impl Attempt {
    pub(crate) fn watch(self) -> Option<StreamAttempt> {
        self.slot.as_ref()?;
        let cancel = self.cancel.clone();
        let deadline = self.deadline;
        let state = Arc::new(Mutex::new(self));
        let weak = Arc::downgrade(&state);
        let watcher = tokio::spawn(async move {
            let outcome = if let Some(end) = deadline {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => Outcome::Cancelled,
                    _ = tokio::time::sleep_until(end.into()) => Outcome::Deadline,
                }
            } else {
                cancel.cancelled().await;
                Outcome::Cancelled
            };
            if let Some(state) = weak.upgrade() {
                let mut attempt = state.lock().unwrap();
                attempt.receipt.outcome = outcome;
                attempt.finish();
            }
        });
        Some(StreamAttempt { state, watcher })
    }

    fn new(
        call: Call,
        ctx: &CallContext,
        endpoint: &str,
        model: &str,
        source: PriceSource,
        quote: BudgetQuote,
    ) -> Result<Self, LlmError> {
        let slot = call
            .sink
            .tx
            .clone()
            .try_reserve_owned()
            .map_err(|_| unavailable())?;
        let mut nonce = [0; 16];
        aws_lc_rs::rand::fill(&mut nonce).map_err(|_| unavailable())?;
        let remaining = ctx
            .budget_cap_microdollars
            .map(|cap| cap.saturating_sub(call.spent.load(Ordering::Relaxed)));
        let (pricing, upper) = match &quote.price {
            CallPrice::Free => (None, Some(0)),
            CallPrice::Unknown => (None, None),
            CallPrice::Priced(p) => (Some(p.clone()), Some(quote.upper_amount(p))),
        };
        let admission = AttemptQuote {
            attempt_id: format!("{:032x}", u128::from_be_bytes(nonce)),
            request_id: ctx.request_id.clone(),
            endpoint: endpoint.into(),
            model: model.into(),
            price_source: source,
            pricing,
            upper_microdollars: upper,
            remaining_microdollars: remaining,
        };
        let receipt = AttemptReceipt {
            quote: admission,
            revision: 1,
            outcome: Outcome::Rejected,
            measurement: Measurement::NeverDispatched,
            usage: Usage::default(),
            provider_request_id: None,
            provider_microdollars: None,
            estimated_microdollars: None,
            retained_microdollars: Some(0),
        };
        Ok(Self {
            slot: Some(slot),
            receipt,
            call,
            reservation: None,
            cancel: ctx.cancel.clone(),
            deadline: ctx.deadline,
            quote,
            generated: 0,
            dispatched: false,
            transport: false,
            wire: Wire::Idle,
            nested: false,
            model_prices: None,
        })
    }

    /// Prices the iterations that name another model with `prices`.
    pub(crate) fn with_model_prices(mut self, prices: ModelPrices) -> Self {
        self.model_prices = Some(prices);
        self
    }

    /// Admits one attempt when the call has a sink. `transport` says the adapter sends every
    /// provider request through the built-in HTTP transport: the attempt then counts as
    /// dispatched only once a request is sent, and a definite HTTP rejection settles at zero.
    /// An opaque adapter counts as dispatched as soon as it is invoked.
    pub(crate) async fn begin(
        ctx: &CallContext,
        endpoint: &str,
        model: &str,
        transport: bool,
        price: impl FnOnce() -> (PriceSource, BudgetQuote),
    ) -> Result<Option<Self>, LlmError> {
        let Some(call) = CALL.with(Clone::clone) else {
            return Ok(None);
        };
        let (source, mut quote) = price();
        let mut attempt = Self::new(call, ctx, endpoint, model, source, quote.clone())?;
        attempt.transport = transport;
        // Hold enough for a cache write, a long-context tier and the requested mode.
        if let CallPrice::Priced(p) = &quote.price {
            quote.price = CallPrice::Priced(quote.upper_pricing(p));
        }
        let mut limited = ctx.clone();
        limited.budget_cap_microdollars = attempt.receipt.quote.remaining_microdollars;
        attempt.reservation = Some(attempt.call.budget.reserve(&limited, &quote)?);
        let (reply, rx) = oneshot::channel();
        let sink = &attempt.call.sink;
        sink.tx
            .try_send(AttemptEvent::Admit {
                quote: attempt.receipt.quote.clone(),
                reply,
            })
            .map_err(|_| unavailable())?;
        attempt.receipt.outcome = Outcome::Dropped;
        match tokio::time::timeout(sink.timeout, rx).await {
            Ok(Ok(true)) if !sink.tx.is_closed() => {}
            other => {
                attempt.receipt.outcome = Outcome::Rejected;
                return Err(if matches!(other, Ok(Ok(false))) {
                    LlmError::budget_exceeded("attempt rejected by accounting sink")
                } else {
                    unavailable()
                });
            }
        }
        if ctx.cancel.is_cancelled()
            || ctx
                .deadline
                .is_some_and(|d| d <= tokio::time::Instant::now().into_std())
        {
            return Err(LlmError::Cancelled);
        }
        // From here an opaque adapter may have contacted the provider. The transport marks
        // transport-backed attempts when it sends.
        attempt.dispatched = !transport;
        Ok(Some(attempt))
    }

    /// Emits a zero-charge replay receipt for a cassette recorded against `endpoint` and
    /// `model`, with the recorded `usage`.
    #[cfg(feature = "vcr")]
    pub(crate) fn replay(
        ctx: &CallContext,
        endpoint: &str,
        model: &str,
        provider_request_id: Option<&str>,
        usage: &Usage,
    ) -> Result<(), LlmError> {
        let Some(call) = CALL.try_with(Clone::clone).ok().flatten() else {
            return Ok(());
        };
        let mut attempt = Self::new(
            call,
            ctx,
            endpoint,
            model,
            PriceSource::Replay,
            BudgetQuote::new(CallPrice::Free, 0, 0),
        )?;
        attempt.receipt.outcome = Outcome::Replay;
        attempt.receipt.usage = usage.clone();
        attempt.receipt.usage.cost_microdollars = None;
        attempt.receipt.provider_request_id = provider_request_id.map(str::to_string);
        attempt.finish();
        Ok(())
    }

    fn observe(&mut self, usage: &Usage, id: &Option<String>) {
        let r = &mut self.receipt;
        if id.is_some() {
            r.provider_request_id.clone_from(id);
        }
        let u = &mut r.usage;
        if usage.reported || usage.total_tokens() > 0 {
            let previous = u.reported || u.total_tokens() > 0;
            if !usage.missing_input {
                u.input_tokens = usage.input_tokens;
            }
            if !usage.missing_output {
                u.output_tokens = usage.output_tokens;
            }
            u.missing_input = usage.missing_input && (!previous || u.missing_input);
            u.missing_output = usage.missing_output && (!previous || u.missing_output);
            u.reported |= usage.reported;
            u.estimated = usage.estimated;
        }
        if !usage.iterations.is_empty() {
            u.iterations.clone_from(&usage.iterations);
        }
        u.reasoning_tokens = usage.reasoning_tokens.or(u.reasoning_tokens);
        u.cached_input_tokens = usage.cached_input_tokens.or(u.cached_input_tokens);
        u.cache_write_tokens = usage.cache_write_tokens.or(u.cache_write_tokens);
        u.cache_write_5m_tokens = usage.cache_write_5m_tokens.or(u.cache_write_5m_tokens);
        u.cache_write_1h_tokens = usage.cache_write_1h_tokens.or(u.cache_write_1h_tokens);
        u.cache_write_30m_tokens = usage.cache_write_30m_tokens.or(u.cache_write_30m_tokens);
        u.cache_write_12h_tokens = usage.cache_write_12h_tokens.or(u.cache_write_12h_tokens);
        // Updates are cumulative. Replace reported counts without losing omitted tools.
        for (name, count) in &usage.server_tool_calls {
            u.server_tool_calls.insert(name.clone(), *count);
        }
        // How the call ran selects the price multipliers the estimate applies.
        for (slot, reported) in [
            (&mut u.speed, &usage.speed),
            (&mut u.service_tier, &usage.service_tier),
            (&mut u.inference_geo, &usage.inference_geo),
            (&mut u.completion_window, &usage.completion_window),
        ] {
            if reported.is_some() {
                slot.clone_from(reported);
            }
        }
        r.provider_microdollars = usage.cost_microdollars.or(r.provider_microdollars);
    }

    pub(crate) fn success(&mut self, usage: &Usage, meta: &ResponseMeta, bytes: u64) {
        self.generated = bytes;
        self.observe(usage, &meta.provider_request_id);
        // Only an adapter's own provider price confirms a bill. A nested client fills its
        // costs from its catalog, which is evidence but not confirmation.
        if usage.cost_microdollars.is_some() && !self.nested {
            self.receipt.measurement = Measurement::Confirmed;
        }
        self.receipt.outcome = Outcome::Success;
        self.finish();
    }

    /// Keeps the attempt open after its call returns, for work that runs on the provider
    /// after the call (a background response): the submitting call's cancellation and
    /// deadline no longer end it, and it holds its reservation and receipt slot until
    /// [`success`](Self::success) or [`stopped`](Self::stopped) settles it, or until it is
    /// dropped, which retains the hold as an abandoned attempt.
    pub(crate) fn park(&mut self) {
        self.cancel = CancellationToken::new();
        self.deadline = None;
    }

    /// Settles an attempt whose provider work ended without an answer (a failed or cancelled
    /// background response) as `outcome`, with the usage the provider reported.
    pub(crate) fn stopped(&mut self, outcome: Outcome, usage: &Usage, id: &Option<String>) {
        self.observe(usage, id);
        self.receipt.outcome = outcome;
        self.finish();
    }

    pub(crate) fn failure(&mut self, error: &LlmError) {
        // Before a transport-backed attempt sends anything, an error's provenance describes
        // something else, such as a failed credential request made while signing.
        let unsent = self.transport && self.wire == Wire::Idle;
        if let Some(p) = error.provenance().filter(|_| !unsent) {
            self.observe(
                p.usage.as_ref().unwrap_or(&Usage::default()),
                &p.provider_request_id,
            );
        }
        self.receipt.outcome = if matches!(error, LlmError::Cancelled) {
            Outcome::Cancelled
        } else {
            Outcome::Failed
        };
        self.finish();
    }

    pub(crate) fn event(&mut self, event: &StreamEvent) {
        self.generated = self.generated.saturating_add(event.generated_bytes());
        match event {
            StreamEvent::MessageStart {
                provider_request_id,
                ..
            } if provider_request_id.is_some() => self
                .receipt
                .provider_request_id
                .clone_from(provider_request_id),
            StreamEvent::UsageUpdate { usage } => self.observe(usage, &None),
            StreamEvent::MessageEnd { usage, meta, .. } => {
                self.success(usage, meta, self.generated)
            }
            _ => {}
        }
    }

    fn finish(&mut self) {
        let Some(slot) = self.slot.take() else { return };
        let r = &mut self.receipt;
        if self.dispatched {
            let success = r.outcome == Outcome::Success;
            let mut priced = r.usage.clone();
            priced.estimate_missing(self.quote.input_tokens, self.generated.div_ceil(4));
            let free = r.quote.price_source == PriceSource::Free;
            r.estimated_microdollars = if free {
                Some(0)
            } else {
                let prices = self.model_prices.as_deref();
                r.quote.pricing.as_ref().map(|p| {
                    priced.estimate_cost_by_model(p, |m| prices.and_then(|price_of| price_of(m)))
                })
            };
            let measured = !r.usage.missing() || r.provider_microdollars.is_some();
            let incomplete = r.usage.missing_input || r.usage.missing_output;
            // The provider answered every request with a status it does not bill and reported
            // no usage. Opaque adapters may have sent traffic the transport never saw.
            let rejected = !success && !measured && self.transport && self.wire == Wire::Rejected;
            if rejected {
                r.estimated_microdollars = Some(0);
            }
            // An interim provider price is evidence, not confirmation of a final bill.
            r.measurement = if rejected {
                Measurement::NotBilled
            } else if free || r.measurement == Measurement::Confirmed {
                Measurement::Confirmed
            } else if measured && (!success || incomplete || r.provider_microdollars.is_some()) {
                Measurement::Partial
            } else if success && r.estimated_microdollars.is_some() {
                Measurement::Estimated
            } else if measured {
                Measurement::Partial
            } else {
                Measurement::Unknown
            };
            r.retained_microdollars = if free || rejected {
                Some(0)
            } else if r.measurement == Measurement::Confirmed {
                r.provider_microdollars
            } else if success {
                r.provider_microdollars.max(r.estimated_microdollars)
            } else {
                r.quote.upper_microdollars.map(|upper| {
                    upper
                        .max(r.provider_microdollars.unwrap_or_default())
                        .max(r.estimated_microdollars.unwrap_or_default())
                })
            };
            let retained = r.retained_microdollars.unwrap_or_default();
            // Attempts of one call can finish concurrently (a stream watcher and a drop), so
            // add atomically, saturating instead of wrapping.
            let spent = &self.call.spent;
            let mut current = spent.load(Ordering::Relaxed);
            while let Err(actual) = spent.compare_exchange_weak(
                current,
                current.saturating_add(retained),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                current = actual;
            }
            if let Some(reservation) = self.reservation.take() {
                reservation.settle(retained);
            }
        } else {
            self.reservation.take();
        }
        slot.send(AttemptEvent::Receipt(r.clone()));
    }
}

impl Drop for Attempt {
    fn drop(&mut self) {
        if self.cancel.is_cancelled() {
            self.receipt.outcome = Outcome::Cancelled;
        } else if self
            .deadline
            .is_some_and(|d| d <= tokio::time::Instant::now().into_std())
        {
            self.receipt.outcome = Outcome::Deadline;
        }
        self.finish();
    }
}
