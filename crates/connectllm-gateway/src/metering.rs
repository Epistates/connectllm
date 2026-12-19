//! Budget reservation, rate tickets and settlement for every billable gateway call.
//!
//! Design: each virtual key with a budget has an in-memory book of `spent` and `reserved`
//! microdollars behind one mutex. `spent` is loaded once from verified events and pending
//! reservations and then kept current by the gateway itself. Before dispatch, a call reserves an
//! estimate (input estimate plus the maximum output tokens, priced from the catalog); the check
//! `spent + reserved + estimate <= cap` and the reservation happen under the same lock, so
//! concurrent calls cannot all pass the check against the same remaining budget. When the call
//! finishes, [`Meter::settle`] moves the reservation to `spent` at the actual cost and writes the
//! audit event. If the call is dropped part-way (client disconnect, timeout), the `Drop` impl
//! settles with the usage seen so far, so an abandoned stream is still billed.
//!
//! The book is per process; the ledger lock keeps a second gateway off the same ledger file.

use crate::auth::{RateTicket, VirtualKeyConfig};
use crate::dialects::IngressDialect;
use crate::error::GatewayError;
use crate::ledger::AuditEntry;
use crate::otel::{GenAiSpan, TraceContext, emit_genai_telemetry, genai_provider_name};
use crate::server::GatewayState;
use connectllm_core::{BillingMode, ChatRequest, ModelPricing, Usage};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;

/// Output tokens assumed when the request sets no limit and the catalog knows none.
const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 8_192;
pub(crate) use connectllm_engine::{estimate_chat_input_tokens, estimate_text_tokens};
#[derive(Debug, Default)]
struct KeyBook {
    spent: u64,
    reserved: u64,
}

/// Per-key spend and outstanding reservations.
#[derive(Debug, Default)]
pub(crate) struct BudgetBook {
    keys: Mutex<HashMap<String, KeyBook>>,
}

impl BudgetBook {
    fn is_loaded(&self, key_id: &str) -> bool {
        self.lock().contains_key(key_id)
    }

    fn load(&self, key_id: &str, spent: u64) {
        self.lock()
            .entry(key_id.to_string())
            .or_insert(KeyBook { spent, reserved: 0 });
    }

    /// Reserves `amount` when it fits under `cap`; otherwise returns `(spent, reserved)`.
    fn try_reserve(&self, key_id: &str, cap: u64, amount: u64) -> Result<(), (u64, u64)> {
        let mut guard = self.lock();
        let book = guard.get_mut(key_id).ok_or((cap, 0))?;
        let committed = book.spent.saturating_add(book.reserved);
        if book.spent >= cap || committed.checked_add(amount).is_none_or(|n| n > cap) {
            return Err((book.spent, book.reserved));
        }
        book.reserved = book.reserved.saturating_add(amount);
        Ok(())
    }

    /// Releases a reservation and adds the actual cost, in one step.
    fn commit(&self, key_id: &str, reserved: u64, actual: u64) {
        let mut guard = self.lock();
        let Some(book) = guard.get_mut(key_id) else {
            return;
        };
        book.reserved = book.reserved.saturating_sub(reserved);
        book.spent = book.spent.saturating_add(actual);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, KeyBook>> {
        self.keys.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What a call is expected to cost, worked out before dispatch.
pub(crate) struct MeterPlan {
    /// `gen_ai.operation.name`.
    pub operation: &'static str,
    /// Ledger `ingress_dialect` value.
    pub dialect_label: &'static str,
    pub request_model: String,
    /// Endpoint recorded if the call is dropped before an endpoint is known.
    pub endpoint_hint: String,
    pub input_estimate: u64,
    pub max_output_tokens: u64,
    /// True when every candidate endpoint is configured as free.
    pub all_free: bool,
    /// True for calls providers don't charge for (token counting).
    pub free: bool,
    pub passthrough: bool,
    /// True for streaming requests (`gen_ai.request.stream`).
    pub stream: bool,
    /// The speed, service tier and geography the request asked for, which select the
    /// catalog's price multipliers for the reservation.
    pub mode: RequestedMode,
}

/// The billing mode a request asks for, owned so a [`MeterPlan`] can keep it.
///
/// The reservation is priced at this mode; settlement prices the mode the provider reports in
/// [`Usage`], which may differ (a `priority` request served at `standard`, say).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RequestedMode {
    pub speed: Option<String>,
    pub service_tier: Option<String>,
    pub inference_geo: Option<String>,
    /// The most times the call may run a model (a compaction pass, refusal fallbacks); zero
    /// counts as one.
    pub runs: u64,
    /// Models named to serve the call after a refusal, whose prices the reservation covers.
    pub fallback_models: Vec<String>,
}

impl RequestedMode {
    /// The mode `req` asks for. Pass-through requests are parsed from the raw body before
    /// dispatch, so their fields are here too.
    pub(crate) fn of(req: &ChatRequest) -> Self {
        let mode = BillingMode::from(req);
        Self {
            speed: mode.speed.map(str::to_string),
            service_tier: mode.service_tier.map(str::to_string),
            inference_geo: mode.inference_geo.map(str::to_string),
            runs: req.max_model_runs(),
            fallback_models: req.fallback_models().map(str::to_string).collect(),
        }
    }

    /// A usage carrying only this mode, from which a [`BillingMode`] can be borrowed.
    fn as_usage(&self) -> Usage {
        let mut usage = Usage::default();
        usage.speed.clone_from(&self.speed);
        usage.service_tier.clone_from(&self.service_tier);
        usage.inference_geo.clone_from(&self.inference_geo);
        usage
    }
}

/// What a finished (or abandoned) call did.
#[derive(Default)]
pub(crate) struct Outcome {
    pub endpoint: String,
    pub response_model: Option<String>,
    pub usage: Usage,
    /// Cost the engine already computed, if any.
    pub cost: Option<u64>,
    pub status: u16,
    /// Provider response id (`gen_ai.response.id`).
    pub response_id: Option<String>,
    /// One finish reason per choice (`gen_ai.response.finish_reasons`).
    pub finish_reasons: Vec<String>,
    /// Low-cardinality failure code (`error.type`); the status code is used when unset.
    pub error_type: Option<String>,
    /// A background response change written in the same ledger transaction as the event.
    pub background: Option<crate::ledger::BackgroundWrite>,
    pub cache_hit: bool,
}

/// One metered call: holds the budget reservation and rate ticket until it is settled.
pub(crate) struct Meter {
    state: Arc<GatewayState>,
    key: Option<VirtualKeyConfig>,
    req_id: String,
    started: Instant,
    trace: TraceContext,
    plan: MeterPlan,
    reserved: u64,
    rate_ticket: Option<RateTicket>,
    settlement: Option<crate::ledger::WriteSlot>,
    dispatched: bool,
    done: bool,
    stream_http_status: Option<u16>,
    /// The key's `max_concurrent` slot, released when the call settles.
    _in_flight: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl Meter {
    /// Checks budget, RPM and TPM for the caller and reserves the estimate.
    pub(crate) async fn begin(
        state: &Arc<GatewayState>,
        key: Option<VirtualKeyConfig>,
        req_id: String,
        trace: TraceContext,
        plan: MeterPlan,
    ) -> Result<Self, GatewayError> {
        state.ledger.writable()?;
        let mut meter = Self {
            state: state.clone(),
            key,
            req_id,
            started: Instant::now(),
            trace,
            plan,
            reserved: 0,
            rate_ticket: None,
            settlement: None,
            dispatched: false,
            done: false,
            stream_http_status: None,
            _in_flight: None,
        };
        let Some(key) = meter.key.clone() else {
            return Ok(meter);
        };
        meter._in_flight =
            state
                .keys
                .try_begin_call(&key)
                .map_err(|rejection| GatewayError::RateLimited {
                    message: rejection.message,
                    retry_after_secs: rejection.retry_after_secs,
                })?;
        if !meter.plan.free {
            // Refuse a request no window can ever admit before reserving any budget.
            tpm_reservation(
                &key,
                meter.plan.input_estimate,
                meter.plan.max_output_tokens,
            )?;
        }

        if let Some(cap) = key.max_budget_microdollars {
            let estimate = meter.estimated_cost()?;
            if !state.budgets.is_loaded(&key.id) {
                let spent = state.ledger.key_spent_microdollars(&key.id).await?;
                state.budgets.load(&key.id, spent);
            }
            state
                .budgets
                .try_reserve(&key.id, cap, estimate)
                .map_err(|(spent, reserved)| {
                    GatewayError::BudgetExceeded(format!(
                        "virtual key `{}` budget exhausted: {spent} spent and {reserved} reserved of {cap} microdollars; the estimate for this call is {estimate}",
                        key.id
                    ))
                })?;
            meter.reserved = estimate;
        }

        let tokens = if meter.plan.free {
            0
        } else {
            tpm_reservation(
                &key,
                meter.plan.input_estimate,
                meter.plan.max_output_tokens,
            )?
        };
        let ticket = state
            .keys
            .check_and_record_rate(&key, tokens)
            .map_err(|rejection| GatewayError::RateLimited {
                message: rejection.message,
                retry_after_secs: rejection.retry_after_secs,
            })?;
        meter.rate_ticket = Some(ticket);
        Ok(meter)
    }

    /// A meter for usage the provider reports after the call was billed at its estimate, such as
    /// the end of a background response. It reserves nothing and checks no limits; it only
    /// needs the ledger to take the entry, and adds the cost to the key's spend.
    pub(crate) async fn begin_completion(
        state: &Arc<GatewayState>,
        key: Option<VirtualKeyConfig>,
        req_id: String,
        trace: TraceContext,
        plan: MeterPlan,
    ) -> Result<Self, GatewayError> {
        state.ledger.writable()?;
        if let Some(key) = &key
            && key.max_budget_microdollars.is_some()
            && !state.budgets.is_loaded(&key.id)
        {
            let spent = state.ledger.key_spent_microdollars(&key.id).await?;
            state.budgets.load(&key.id, spent);
        }
        Ok(Self {
            state: state.clone(),
            key,
            req_id,
            started: Instant::now(),
            trace,
            plan,
            reserved: 0,
            rate_ticket: None,
            settlement: None,
            dispatched: false,
            done: false,
            stream_http_status: None,
            _in_flight: None,
        })
    }

    pub(crate) fn req_id(&self) -> &str {
        &self.req_id
    }

    pub(crate) fn input_estimate(&self) -> u64 {
        self.plan.input_estimate
    }

    /// Marks the call as sent upstream; from here on a drop is billed.
    pub(crate) async fn dispatched(&mut self) -> Result<(), GatewayError> {
        // Reserve the final write first so both cancellation and settlement can
        // enqueue it synchronously. Never wait for a second slot while holding one.
        let slot = || {
            self.state
                .ledger
                .try_write_slot()
                .ok_or(GatewayError::Ledger(crate::ledger::LedgerError::Busy))
        };
        let settlement = slot()?;
        if self.reserved > 0
            && let Some(key) = &self.key
        {
            let reply = slot()?.hold(key.id.clone(), self.req_id.clone(), self.reserved);
            self.settlement = Some(settlement);
            let result = reply
                .await
                .map_err(|_| crate::ledger::LedgerError::WriterGone)?;
            if let Err(err) = result {
                // A failed transaction inserted no reservation to void.
                self.settlement.take();
                return Err(err.into());
            }
        } else {
            self.settlement = Some(settlement);
        }
        self.dispatched = true;
        Ok(())
    }

    fn estimated_cost(&self) -> Result<u64, GatewayError> {
        if self.plan.all_free || self.plan.free {
            return Ok(0);
        }
        let pricing = price_for(&self.state, &self.plan.request_model).ok_or_else(|| {
            GatewayError::Forbidden(format!(
                "model `{}` has no price in the catalog, so a budgeted key cannot use it; add it to the catalog or set `fallback_pricing`",
                self.plan.request_model
            ))
        })?;
        // Bound by the dearest cache rate and any long-context tier the estimate could reach,
        // at the multipliers of the mode the request asked for, at the dearest model that may
        // serve, for every model run the request may make.
        let mode = self.plan.mode.as_usage();
        let mut usage = Usage::default();
        usage.input_tokens = self.plan.input_estimate;
        usage.output_tokens = self.plan.max_output_tokens;
        let alternates = self
            .plan
            .mode
            .fallback_models
            .iter()
            .map(|m| {
                price_for(&self.state, m).ok_or_else(|| {
                    GatewayError::Forbidden(format!("unpriced fallback model `{m}`"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(std::iter::once(pricing)
            .chain(alternates)
            .map(|p| {
                let bound = p.upper_bound(self.plan.input_estimate, BillingMode::from(&mode));
                usage.estimate_cost_microdollars(&bound)
            })
            .max()
            .unwrap_or_default()
            .saturating_mul(self.plan.mode.runs.max(1)))
    }

    /// Settles the call, waits for the ledger write and fails if it does not succeed. Returns
    /// false when the outcome's [`BackgroundWrite::Settle`](crate::ledger::BackgroundWrite)
    /// wrote no event (the response was settled already, or nothing was left to bill).
    pub(crate) async fn settle(mut self, outcome: Outcome) -> Result<bool, GatewayError> {
        let reply = self.send(outcome);
        let written = reply
            .await
            .map_err(|_| crate::ledger::LedgerError::WriterGone)??;
        Ok(written.is_some())
    }

    /// Settles without waiting for the ledger write (for `Drop`).
    fn settle_detached(&mut self, outcome: Outcome) {
        drop(self.send(outcome));
    }

    /// Builds the audit entry and queues it. A background response's event bills only what
    /// the ledger has not billed for it yet, so the budget, metrics and telemetry follow the
    /// event as the ledger writes it; the others are published before the write.
    fn send(
        &mut self,
        mut outcome: Outcome,
    ) -> oneshot::Receiver<Result<Option<String>, crate::ledger::LedgerError>> {
        self.done = true;
        let background = outcome.background.take();
        let (entry, publish) = self.finish(&outcome);
        let slot = self
            .settlement
            .take()
            .expect("dispatch reserved ledger capacity");
        match background {
            Some(write) => slot.settle_then(entry, write, move |written, change| {
                publish.apply(written, change)
            }),
            other => {
                publish.apply(Some(&entry), Default::default());
                slot.settle(entry, other)
            }
        }
    }

    /// Settles rate usage and builds the audit entry, with what publishes it: the budget
    /// commit, metrics and telemetry.
    fn finish(&mut self, outcome: &Outcome) -> (AuditEntry, Publish) {
        let state = &self.state;
        let endpoint = state.client.endpoints().get(&outcome.endpoint);
        let is_local = endpoint.is_some_and(|e| !e.billable());
        let cost = if is_local || self.plan.free {
            0
        } else {
            outcome.cost.unwrap_or_else(|| {
                price_for(state, &self.plan.request_model)
                    .or_else(|| {
                        outcome
                            .response_model
                            .as_deref()
                            .and_then(|m| price_for(state, m))
                    })
                    .map(|p| {
                        // A fallback model's iteration at that model's rates.
                        outcome
                            .usage
                            .estimate_cost_by_model(&p, |m| price_for(state, m))
                    })
                    .unwrap_or(0)
            })
        };
        if let Some(key) = &self.key
            && let Some(ticket) = self.rate_ticket
        {
            state
                .keys
                .settle_tokens(&key.id, ticket, outcome.usage.billed_tokens());
        }
        let budget = self
            .key
            .as_ref()
            .filter(|k| k.max_budget_microdollars.is_some())
            .map(|k| (k.id.clone(), std::mem::take(&mut self.reserved)));
        self.reserved = 0;

        let entry = AuditEntry {
            timestamp_ms: now_ms(),
            request_id: self.req_id.clone(),
            key_id: self
                .key
                .as_ref()
                .map(|k| k.id.clone())
                .unwrap_or_else(|| "anonymous".into()),
            ingress_dialect: self.plan.dialect_label.into(),
            usage_source: Some(
                if outcome.cache_hit {
                    "cache_hit"
                } else if self.plan.free {
                    "free"
                } else if outcome.usage.estimated && outcome.status >= 400 {
                    "partial"
                } else if outcome.usage.estimated {
                    "estimated"
                } else if outcome.usage.missing() {
                    "unavailable"
                } else {
                    "reported"
                }
                .into(),
            ),
            endpoint: outcome.endpoint.clone(),
            model: outcome
                .response_model
                .clone()
                .unwrap_or_else(|| self.plan.request_model.clone()),
            input_tokens: outcome.usage.input_tokens,
            output_tokens: outcome.usage.output_tokens,
            cached_input_tokens: outcome.usage.cached_input_tokens.unwrap_or(0),
            reasoning_tokens: outcome.usage.reasoning_tokens.unwrap_or(0),
            cost_microdollars: cost,
            latency_ms: self.started.elapsed().as_millis() as u64,
            status: outcome.status,
            zdr: endpoint.is_some_and(|e| e.zdr),
            passthrough: self.plan.passthrough,
        };

        let described = state.endpoint_telemetry.get(&outcome.endpoint);
        let span = GenAiSpan {
            http_status: self.stream_http_status.unwrap_or(entry.status),
            operation: self.plan.operation,
            provider: described.map(|d| d.provider.clone()).unwrap_or_else(|| {
                endpoint
                    .map(|e| genai_provider_name(e.protocol, e.custom_protocol.as_deref()))
                    .unwrap_or_else(|| "unknown".into())
            }),
            server_address: described.and_then(|d| d.server_address.clone()),
            server_port: described.and_then(|d| d.server_port),
            request_model: self.plan.request_model.clone(),
            stream: self.plan.stream,
            response_model: outcome.response_model.clone(),
            response_id: outcome.response_id.clone(),
            finish_reasons: outcome.finish_reasons.clone(),
            error_type: outcome
                .error_type
                .clone()
                .or_else(|| (entry.status >= 400).then(|| entry.status.to_string())),
            cache_write_input_tokens: outcome.usage.cache_write_tokens.unwrap_or(0),
            trace: self.trace.clone(),
        };
        let publish = Publish {
            state: state.clone(),
            budget,
            label: metric_model_label(state, self.key.as_ref(), &entry.model),
            known_endpoint: endpoint.is_some(),
            span,
        };
        (entry, publish)
    }
}

/// What a settled call publishes once its audit entry is final: the budget commit, metrics
/// and telemetry.
struct Publish {
    state: Arc<GatewayState>,
    /// The key with a budget and the amount the call reserved on it.
    budget: Option<(String, u64)>,
    label: String,
    known_endpoint: bool,
    span: GenAiSpan,
}

impl Publish {
    /// Publishes `entry`. With `None`, no event was written: the reservation is released and
    /// nothing is recorded.
    fn apply(self, entry: Option<&AuditEntry>, change: crate::ledger::HoldChange) {
        let state = &self.state;
        if let Some((key, reserved)) = &self.budget
            && let Some(book) = state.budgets.lock().get_mut(key)
        {
            book.reserved = book.reserved.saturating_sub(*reserved);
            book.spent = book
                .spent
                .saturating_sub(change.released)
                .saturating_add(change.retained)
                .saturating_add(entry.map_or(0, |e| e.cost_microdollars));
        }
        let Some(entry) = entry else {
            return;
        };
        emit_genai_telemetry(entry, &self.span);
        if self.known_endpoint {
            state.metrics.record(entry, &self.label);
        } else {
            let mut bounded = entry.clone();
            bounded.endpoint = "unknown".into();
            state.metrics.record(&bounded, &self.label);
        }
        if let Some(otlp) = &state.otlp {
            otlp.try_emit(entry, &self.span);
        }
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        if self.dispatched {
            // The call went upstream and was abandoned (client disconnect, timeout or
            // shutdown). The prompt was sent, so bill the input estimate at the mode it was
            // sent with.
            let shutdown = self.state.shutdown.is_cancelled();
            let outcome = Outcome {
                endpoint: self.plan.endpoint_hint.clone(),
                response_model: None,
                usage: {
                    let mut usage = self.plan.mode.as_usage();
                    usage.input_tokens = self.plan.input_estimate;
                    usage.estimated = true;
                    usage
                },
                cost: None,
                status: if shutdown { 503 } else { 499 },
                finish_reasons: vec!["interrupted".into()],
                error_type: Some(
                    if shutdown {
                        GatewayError::ShuttingDown.code()
                    } else {
                        "client_abandoned"
                    }
                    .into(),
                ),
                ..Default::default()
            };
            self.settle_detached(outcome);
        } else if let Some(key) = &self.key {
            if let Some(slot) = self.settlement.take() {
                slot.void(key.id.clone(), self.req_id.clone());
            }
            self.state.budgets.commit(&key.id, self.reserved, 0);
            if let Some(ticket) = self.rate_ticket {
                self.state.keys.settle_tokens(&key.id, ticket, 0);
            }
        }
    }
}

/// Usage seen on a stream so far, settled when the stream ends or is dropped.
pub(crate) struct StreamMeter {
    meter: Option<Meter>,
    pub usage: Usage,
    anthropic_usage: Value,
    /// True once the upstream reported its final usage.
    pub usage_final: bool,
    /// Characters of generated content seen, for estimating output when usage is missing.
    pub generated_chars: u64,
    pub endpoint: String,
    pub response_model: Option<String>,
    /// Cost the engine computed, when it reported one.
    pub cost: Option<u64>,
    /// Status recorded in the ledger.
    pub status: u16,
    /// Status of the upstream response head; 4xx/5xx means the upstream rejected the call.
    upstream_status: u16,
    /// Provider response id, once seen.
    pub response_id: Option<String>,
    /// Finish reasons seen so far, one per choice.
    pub finish_reasons: Vec<String>,
    /// Why the stream stopped early, when it did (`error.type`).
    pub error_type: Option<String>,
    /// A background response change to write with the stream's ledger event.
    pub background: Option<crate::ledger::BackgroundWrite>,
}

impl StreamMeter {
    pub(crate) fn new(mut meter: Meter, endpoint: String, status: u16) -> Self {
        meter.stream_http_status = Some(status);
        Self {
            meter: Some(meter),
            usage: Usage::default(),
            anthropic_usage: Value::Null,
            usage_final: false,
            generated_chars: 0,
            endpoint,
            response_model: None,
            cost: None,
            status,
            upstream_status: status,
            response_id: None,
            finish_reasons: Vec::new(),
            error_type: None,
            background: None,
        }
    }

    fn outcome(&mut self, complete: bool) -> Outcome {
        let input_estimate = self.meter.as_ref().map_or(0, Meter::input_estimate);
        let usage = settled_usage(
            &self.usage,
            complete && self.usage_final,
            self.upstream_status >= 400,
            input_estimate,
            self.generated_chars,
        );
        Outcome {
            endpoint: self.endpoint.clone(),
            response_model: self.response_model.clone(),
            cost: if complete && self.usage_final {
                self.cost
            } else {
                None
            },
            usage,
            status: self.status,
            response_id: self.response_id.clone(),
            finish_reasons: if self.finish_reasons.is_empty() && !complete {
                vec![
                    if matches!(self.status, 499 | 503) {
                        "interrupted"
                    } else {
                        "error"
                    }
                    .into(),
                ]
            } else {
                self.finish_reasons.clone()
            },
            error_type: self.error_type.clone(),
            background: self.background.take(),
            cache_hit: false,
        }
    }

    /// Records that the gateway cut the stream short for shutdown (status 503).
    pub(crate) fn stopped_for_shutdown(&mut self) {
        self.status = 503;
        self.error_type = Some(GatewayError::ShuttingDown.code().into());
    }

    /// Settles after the upstream stream ended. `complete` is false when it ended with an error
    /// (set `status` first).
    pub(crate) async fn finish(mut self, complete: bool) {
        if let Err(err) = self.settle(complete).await {
            tracing::error!(error=%err,"failed settling streamed call");
        }
    }

    /// Take the meter before awaiting the writer so cancellation cannot settle twice.
    pub(crate) async fn settle(&mut self, complete: bool) -> Result<(), GatewayError> {
        if !complete && (200..300).contains(&self.status) {
            self.status = 502;
        }
        tracing::info!(
            upstream_status = self.upstream_status,
            completion_status = self.status,
            complete,
            "gateway stream finished"
        );
        let outcome = self.outcome(complete);
        if let Some(meter) = self.meter.take() {
            meter.settle(outcome).await?;
        }
        Ok(())
    }
}

impl Drop for StreamMeter {
    fn drop(&mut self) {
        if let Some(meter) = &self.meter {
            if meter.state.shutdown.is_cancelled() {
                // Shutdown closed the connection before the stream noticed the cancellation.
                self.stopped_for_shutdown();
            } else {
                // The client went away (or stopped reading) before the stream ended.
                self.status = 499;
                self.error_type
                    .get_or_insert_with(|| "client_abandoned".into());
            }
            tracing::info!(
                upstream_status = self.upstream_status,
                completion_status = self.status,
                "gateway stream abandoned"
            );
            let outcome = self.outcome(false);
            if let Some(mut meter) = self.meter.take() {
                meter.settle_detached(outcome);
            }
        }
    }
}

/// Usage to bill. Trusts the upstream report when it is final, and bills only what was reported
/// when the upstream rejected the call (error status before any output). Otherwise fills in the
/// input estimate and an output estimate from the generated characters seen.
pub(crate) fn settled_usage(
    seen: &Usage,
    reported_final: bool,
    upstream_rejected: bool,
    input_estimate: u64,
    generated_chars: u64,
) -> Usage {
    if upstream_rejected {
        return seen.clone();
    }
    let mut usage = seen.clone();
    if reported_final {
        usage.estimate_missing(input_estimate, generated_chars.div_ceil(4));
        return usage;
    }
    usage.estimated = true;
    if usage.input_tokens == 0 && (!usage.reported || usage.missing_input) {
        usage.input_tokens = input_estimate;
    }
    usage.output_tokens = usage.output_tokens.max(generated_chars.div_ceil(4));
    usage
}

/// Tokens a call reserves in its key's TPM window: the input estimate plus the most output it
/// may produce, capped at the limit itself. Without the cap, a `max_tokens` (or the catalog's or
/// the 8,192 default) above the limit would make every request wait for a window that can never
/// hold it. The window is corrected to the actual usage when the call settles.
///
/// Fails, without retry advice, when the input estimate alone exceeds the limit.
pub(crate) fn tpm_reservation(
    key: &VirtualKeyConfig,
    input_estimate: u64,
    max_output_tokens: u64,
) -> Result<u64, GatewayError> {
    let wanted = input_estimate.saturating_add(max_output_tokens);
    let Some(tpm) = key.tpm_limit else {
        return Ok(wanted);
    };
    if input_estimate > tpm {
        return Err(GatewayError::TokenLimitExceeded(format!(
            "this request's input is estimated at {input_estimate} tokens, more than the {tpm} tokens per minute virtual key `{}` allows; shorten the input or raise `tpm_limit`",
            key.id
        )));
    }
    Ok(wanted.min(tpm))
}

/// Catalog price for `model`, or the configured fallback price.
pub(crate) fn price_for(state: &GatewayState, model: &str) -> Option<ModelPricing> {
    state
        .client
        .catalog()
        .billable_price(model)
        .cloned()
        .or_else(|| state.fallback_pricing.clone())
}

/// Most output tokens the call may produce: the request's limit, else the catalog's, else 8192.
pub(crate) fn max_output_tokens(state: &GatewayState, model: &str, limit: Option<u32>) -> u64 {
    if let Some(n) = limit {
        return u64::from(n);
    }
    state
        .client
        .catalog()
        .resolve(model)
        .map(|c| c.capabilities.max_output_tokens)
        .filter(|n| *n > 0)
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
}

/// Prometheus label for a model: the id when it is in the catalog or the key's allowlist,
/// otherwise `other`, so clients cannot create unbounded label values.
pub(crate) fn metric_model_label(
    state: &GatewayState,
    key: Option<&VirtualKeyConfig>,
    model: &str,
) -> String {
    let known = state.client.catalog().resolve(model).is_some()
        || key.is_some_and(|k| k.allowed_models.iter().any(|m| m == model));
    if known {
        model
            .chars()
            .take(crate::otel::MAX_MODEL_LABEL_LEN)
            .collect()
    } else {
        "other".into()
    }
}

/// Folds one parsed SSE event from a pass-through stream into the stream meter.
pub(crate) fn observe_sse_event(dialect: IngressDialect, meter: &mut StreamMeter, raw: &Value) {
    use connectllm_engine::protocols::parse_usage;
    let protocol = dialect.wire_protocol();
    if meter.response_model.is_none() {
        meter.response_model = response_model_of(dialect, raw);
    }
    meter.generated_chars = meter
        .generated_chars
        .saturating_add(sse_generated_chars(dialect, raw));
    observe_response_identity(
        dialect,
        raw,
        &mut meter.response_id,
        &mut meter.finish_reasons,
    );
    match dialect {
        IngressDialect::OpenResponses => {
            if raw.get("response").and_then(|r| r.get("usage")).is_some()
                && let Some(u) = parse_usage(protocol, raw)
            {
                meter.usage = u;
                meter.usage_final = true;
            }
        }
        IngressDialect::OpenAiChat => {
            if raw.get("usage").is_some_and(Value::is_object)
                && let Some(u) = parse_usage(protocol, raw)
            {
                meter.usage = u;
                meter.usage_final = true;
            }
        }
        IngressDialect::AnthropicMessages => {
            let update = match raw["type"].as_str() {
                Some("message_start") => &raw["message"]["usage"],
                Some("message_delta") => &raw["usage"],
                _ => return,
            };
            if update.is_object() {
                meter.usage = connectllm_engine::protocols::merge_anthropic_usage(
                    &mut meter.anthropic_usage,
                    update,
                );
                meter.usage_final |= raw["type"] == "message_delta";
            }
        }
        IngressDialect::GeminiGenerate => {
            if let Some(u) = parse_usage(protocol, raw) {
                meter.usage = u;
                meter.usage_final = true;
            }
        }
    }
}

/// Records the response id and finish reasons a native response body or stream event carries.
/// Later events overwrite earlier ones, so a stream ends with its final reasons.
pub(crate) fn observe_response_identity(
    dialect: IngressDialect,
    raw: &Value,
    response_id: &mut Option<String>,
    finish_reasons: &mut Vec<String>,
) {
    fn text(v: Option<&Value>) -> Option<&str> {
        v.and_then(Value::as_str).filter(|s| !s.is_empty())
    }
    let (id, reasons): (Option<&str>, Vec<String>) = match dialect {
        IngressDialect::OpenAiChat => (
            text(raw.get("id")),
            raw.get("choices")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|c| text(c.get("finish_reason")).map(str::to_string))
                .collect(),
        ),
        IngressDialect::OpenResponses => {
            let response = raw.get("response").unwrap_or(raw);
            let status = text(response.get("status"));
            let reason = response
                .get("incomplete_details")
                .and_then(|d| text(d.get("reason")))
                .or(status.filter(|s| matches!(*s, "completed" | "incomplete" | "failed")));
            (
                text(response.get("id")),
                reason.map(str::to_string).into_iter().collect(),
            )
        }
        IngressDialect::AnthropicMessages => {
            let message = raw.get("message").unwrap_or(raw);
            let reason = text(raw.get("delta").and_then(|d| d.get("stop_reason")))
                .or_else(|| text(message.get("stop_reason")));
            (
                text(message.get("id")),
                reason.map(str::to_string).into_iter().collect(),
            )
        }
        IngressDialect::GeminiGenerate => (
            text(raw.get("responseId")),
            raw.get("candidates")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|c| text(c.get("finishReason")).map(str::to_string))
                .collect(),
        ),
    };
    if let Some(id) = id
        && response_id.is_none()
    {
        *response_id = Some(id.to_string());
    }
    if !reasons.is_empty() {
        *finish_reasons = reasons;
    }
}

/// Model name reported by an upstream response or stream event.
pub(crate) fn response_model_of(dialect: IngressDialect, raw: &Value) -> Option<String> {
    let found = match dialect {
        IngressDialect::OpenAiChat => raw.get("model"),
        IngressDialect::OpenResponses => raw
            .get("response")
            .and_then(|r| r.get("model"))
            .or_else(|| raw.get("model")),
        IngressDialect::AnthropicMessages => raw
            .get("message")
            .and_then(|m| m.get("model"))
            .or_else(|| raw.get("model")),
        IngressDialect::GeminiGenerate => raw.get("modelVersion"),
    };
    found
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Exclude response metadata and counters from partial unary output estimates.
pub(crate) fn unary_generated_bytes(dialect: IngressDialect, raw: &Value) -> u64 {
    let blocks = match dialect {
        IngressDialect::OpenAiChat | IngressDialect::GeminiGenerate => {
            return sse_generated_chars(dialect, raw);
        }
        IngressDialect::AnthropicMessages => raw.get("content"),
        IngressDialect::OpenResponses => raw.get("output"),
    };
    let text = |v: &Value| {
        ["text", "thinking", "arguments", "refusal"]
            .into_iter()
            .filter_map(|k| v.get(k).and_then(Value::as_str))
            .map(|s| s.len() as u64)
            .sum::<u64>()
    };
    blocks
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|block| {
            text(block)
                + block.get("input").map_or(0, |v| v.to_string().len() as u64)
                + ["content", "summary"]
                    .into_iter()
                    .filter_map(|k| block.get(k).and_then(Value::as_array))
                    .flatten()
                    .map(text)
                    .sum::<u64>()
        })
        .sum()
}

/// Characters of generated content (text, reasoning, tool arguments) in one stream event.
fn sse_generated_chars(dialect: IngressDialect, raw: &Value) -> u64 {
    let str_len = |v: Option<&Value>| v.and_then(Value::as_str).map_or(0, str::len) as u64;
    match dialect {
        IngressDialect::OpenAiChat => raw
            .get("choices")
            .and_then(Value::as_array)
            .map(|choices| {
                choices
                    .iter()
                    .filter_map(|c| c.get("delta").or_else(|| c.get("message")))
                    .map(|d| {
                        let tools: u64 = d
                            .get("tool_calls")
                            .and_then(Value::as_array)
                            .map(|calls| {
                                calls
                                    .iter()
                                    .map(|c| {
                                        str_len(c.get("function").and_then(|f| f.get("arguments")))
                                    })
                                    .sum()
                            })
                            .unwrap_or(0);
                        str_len(d.get("content"))
                            + str_len(d.get("reasoning_content"))
                            + str_len(d.get("reasoning"))
                            + str_len(d.get("refusal"))
                            + tools
                    })
                    .sum()
            })
            .unwrap_or(0),
        IngressDialect::AnthropicMessages => {
            if raw.get("type").and_then(Value::as_str) != Some("content_block_delta") {
                return 0;
            }
            let d = raw.get("delta");
            str_len(d.and_then(|d| d.get("text")))
                + str_len(d.and_then(|d| d.get("thinking")))
                + str_len(d.and_then(|d| d.get("partial_json")))
        }
        IngressDialect::OpenResponses => {
            let is_delta = raw
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.ends_with(".delta"));
            if is_delta {
                str_len(raw.get("delta"))
            } else {
                0
            }
        }
        IngressDialect::GeminiGenerate => raw
            .get("candidates")
            .and_then(Value::as_array)
            .map(|cands| {
                cands
                    .iter()
                    .filter_map(|c| c.get("content").and_then(|c| c.get("parts")))
                    .filter_map(Value::as_array)
                    .flatten()
                    .map(|p| {
                        str_len(p.get("text"))
                            + p.get("functionCall")
                                .map_or(0, |f| f.to_string().len() as u64)
                    })
                    .sum()
            })
            .unwrap_or(0),
    }
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{AuditLedger, BackgroundWrite, LedgerKey};
    use crate::{VirtualKeyConfig, VirtualKeyStore};

    fn priced_state(key: &VirtualKeyConfig) -> Arc<GatewayState> {
        let mut state = GatewayState::new(
            connectllm_engine::Client::builder().build(),
            VirtualKeyStore::new(vec![key.clone()]),
            AuditLedger::open_in_memory(LedgerKey::generate().unwrap()).unwrap(),
        );
        // $1 per million tokens each way; fast mode costs six times as much.
        state.fallback_pricing =
            Some(ModelPricing::new(1_000_000, 1_000_000).with_multiplier("speed:fast", 6_000));
        Arc::new(state)
    }

    fn plan(mode: RequestedMode) -> MeterPlan {
        MeterPlan {
            operation: "chat",
            dialect_label: "anthropic_messages",
            request_model: "unlisted-model".into(),
            endpoint_hint: "test".into(),
            input_estimate: 1_000,
            max_output_tokens: 1_000,
            all_free: false,
            free: false,
            passthrough: false,
            stream: false,
            mode,
        }
    }

    /// A key's budget counts what the ledger billed for a background response, not what each
    /// connection reported: a retrieval and the submitting stream that both saw the final
    /// usage add it once, and the stream's reservation is still released.
    #[tokio::test]
    async fn budgets_count_background_usage_once() {
        let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
        key.max_budget_microdollars = Some(1_000_000);
        let state = priced_state(&key);
        let trace = || TraceContext::from_headers(&http::HeaderMap::new());
        state
            .ledger
            .remember_background(crate::ledger::BackgroundRecord {
                id: "resp_b".into(),
                owner: Some("tenant".into()),
                endpoint: "test".into(),
                model: "unlisted-model".into(),
                billed: Default::default(),
                settled: false,
                created_ms: now_ms(),
                stream_request: None,
            })
            .await
            .unwrap();
        let mut usage = Usage::default();
        usage.input_tokens = 1_000;
        usage.output_tokens = 500;
        let book = || {
            let keys = state.budgets.lock();
            let book = &keys["tenant"];
            (book.spent, book.reserved)
        };

        let mut stream = Meter::begin(
            &state,
            Some(key.clone()),
            "stream".into(),
            trace(),
            plan(RequestedMode::default()),
        )
        .await
        .unwrap();
        stream.dispatched().await.unwrap();
        assert_eq!(book(), (0, 2_000));

        for id in ["get-1", "get-2"] {
            let mut plan = plan(RequestedMode::default());
            plan.input_estimate = 0;
            plan.max_output_tokens = 0;
            let mut follow_up =
                Meter::begin_completion(&state, Some(key.clone()), id.into(), trace(), plan)
                    .await
                    .unwrap();
            follow_up.dispatched().await.unwrap();
            follow_up
                .settle(Outcome {
                    endpoint: "test".into(),
                    usage: usage.clone(),
                    status: 200,
                    background: Some(BackgroundWrite::Settle("resp_b".into())),
                    ..Default::default()
                })
                .await
                .unwrap();
        }
        // 1,500 tokens at $1 per million, once.
        assert_eq!(book(), (1_500, 2_000));

        assert!(
            stream
                .settle(Outcome {
                    endpoint: "test".into(),
                    usage,
                    status: 200,
                    background: Some(BackgroundWrite::Stream {
                        id: "resp_b".into(),
                        r#final: true,
                    }),
                    ..Default::default()
                })
                .await
                .unwrap()
        );
        assert_eq!(book(), (1_500, 0));
        assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    }

    #[tokio::test]
    async fn a_budget_requires_a_quote_for_every_refusal_fallback() {
        let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
        key.max_budget_microdollars = Some(1_000_000);
        let mut state = priced_state(&key);
        let make_plan = || {
            let mut p = plan(RequestedMode::default());
            p.request_model = "gpt-5.4-mini".into();
            p.mode.runs = 2;
            p.mode.fallback_models.push("unlisted-model".into());
            p
        };
        let trace = || TraceContext::from_headers(&http::HeaderMap::new());
        Arc::get_mut(&mut state).unwrap().fallback_pricing = None;
        let result = Meter::begin(
            &state,
            Some(key.clone()),
            "unknown".into(),
            trace(),
            make_plan(),
        )
        .await;
        assert!(matches!(result, Err(GatewayError::Forbidden(_))));
        drop(result);
        Arc::get_mut(&mut state).unwrap().fallback_pricing =
            Some(ModelPricing::new(10_000_000, 20_000_000));
        let meter = Meter::begin(&state, Some(key), "known".into(), trace(), make_plan())
            .await
            .unwrap();
        assert_eq!(meter.reserved, 60_000);
    }

    #[tokio::test]
    async fn holds_price_the_requested_mode_and_settlement_the_reported_one() {
        let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
        key.max_budget_microdollars = Some(1_000_000);
        let state = priced_state(&key);
        let trace = || TraceContext::from_headers(&http::HeaderMap::new());

        let standard = Meter::begin(
            &state,
            Some(key.clone()),
            "standard".into(),
            trace(),
            plan(RequestedMode::default()),
        )
        .await
        .unwrap();
        // 2,000 tokens at $1 per million.
        assert_eq!(standard.reserved, 2_000);
        drop(standard);

        let mut req = ChatRequest::new("unlisted-model", Vec::new());
        req.speed = Some("fast".into());
        let mut fast = Meter::begin(
            &state,
            Some(key.clone()),
            "fast".into(),
            trace(),
            plan(RequestedMode::of(&req)),
        )
        .await
        .unwrap();
        assert_eq!(fast.reserved, 12_000);

        // The provider served the call at standard speed: it settles at the base rate.
        let mut usage = Usage::default();
        usage.input_tokens = 1_000;
        usage.output_tokens = 500;
        let served = |usage: &Usage| Outcome {
            usage: usage.clone(),
            status: 200,
            ..Default::default()
        };
        // Budgets follow the entry once it is published.
        let (entry, publish) = fast.finish(&served(&usage));
        publish.apply(Some(&entry), Default::default());
        assert_eq!(entry.cost_microdollars, 1_500);
        fast.done = true;

        let mut fast_again = Meter::begin(
            &state,
            Some(key.clone()),
            "fast-again".into(),
            trace(),
            plan(RequestedMode::of(&req)),
        )
        .await
        .unwrap();
        usage.speed = Some("fast".into());
        let (entry, publish) = fast_again.finish(&served(&usage));
        publish.apply(Some(&entry), Default::default());
        assert_eq!(entry.cost_microdollars, 9_000);
        fast_again.done = true;
        assert_eq!(state.budgets.lock()[&key.id].reserved, 0);
        assert_eq!(state.budgets.lock()[&key.id].spent, 10_500);
    }

    #[test]
    fn requested_mode_reads_every_billing_field() {
        let mut req = ChatRequest::new("m", Vec::new());
        req.speed = Some("fast".into());
        req.service_tier = Some("priority".into());
        req.inference_geo = Some("us".into());
        let mode = RequestedMode::of(&req);
        let usage = mode.as_usage();
        assert_eq!(BillingMode::from(&usage), BillingMode::from(&req));
    }
}
