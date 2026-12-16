//! OpenAI Responses background mode: submission bookkeeping and the follow-up endpoints.
//!
//! A `background: true` request is passed through to a native OpenAI Responses endpoint like any
//! other. The gateway then remembers which key submitted the response and which endpoint holds
//! it, so `GET /v1/responses/{id}` (retrieve, or stream again with `stream=true` and
//! `starting_after`) and `POST /v1/responses/{id}/cancel` can be forwarded to that same
//! endpoint. A key can only reach its own responses.
//!
//! The queued reply carries no usage, so the submission is billed at the input estimate. The
//! first retrieval, cancellation or stream that shows the response stopped with usage is billed
//! once more, for the usage the provider reports less the input already billed.

use super::{
    CancelOnDrop, GatewayState, StreamStop, authenticate, next_or_stop, next_request_id,
    relay_upstream_headers, until_shutdown,
};
use crate::auth::VirtualKeyConfig;
use crate::dialects::IngressDialect;
use crate::error::GatewayError;
use crate::metering::{Meter, MeterPlan, Outcome, RequestedMode, response_model_of};
use crate::otel::TraceContext;
use axum::body::Body;
use axum::extract::{Path, RawQuery, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use connectllm_core::{CallContext, RawHttpRequest};
use connectllm_engine::protocols::{SseParser, parse_usage};
use futures_util::StreamExt;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

/// The most background responses the gateway remembers. The oldest are forgotten first.
const MAX_TRACKED: usize = 10_000;

/// A background response the gateway submitted.
#[derive(Debug, Clone)]
pub(crate) struct BackgroundEntry {
    /// The virtual key that submitted it; `None` on a gateway without keys.
    owner: Option<String>,
    endpoint: String,
    model: String,
    /// Input tokens already billed at submission, from the estimate.
    billed_input: u64,
    /// True once the provider's final usage was billed.
    settled: bool,
}

/// Who submitted a background request, carried from routing to the response relay.
#[derive(Debug, Clone)]
pub(crate) struct BackgroundSubmit {
    pub owner: Option<String>,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, BackgroundEntry>,
    order: VecDeque<String>,
}

/// The background responses this gateway process submitted, by provider response id.
#[derive(Default)]
pub(crate) struct BackgroundRegistry {
    inner: Mutex<Inner>,
}

impl BackgroundRegistry {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn insert(&self, id: String, entry: BackgroundEntry) {
        let mut inner = self.lock();
        if inner.entries.insert(id.clone(), entry).is_none() {
            inner.order.push_back(id);
        }
        while inner.order.len() > MAX_TRACKED {
            if let Some(oldest) = inner.order.pop_front() {
                inner.entries.remove(&oldest);
            }
        }
    }

    /// The entry for `id`, when `owner` submitted it.
    fn get(&self, id: &str, owner: Option<&str>) -> Option<BackgroundEntry> {
        self.lock()
            .entries
            .get(id)
            .filter(|e| e.owner.as_deref() == owner)
            .cloned()
    }

    /// Takes the right to bill the final usage; `None` when it was already billed or is being.
    fn claim_settlement(&self, id: &str) -> Option<BackgroundEntry> {
        let mut inner = self.lock();
        let entry = inner.entries.get_mut(id)?;
        if entry.settled {
            return None;
        }
        entry.settled = true;
        Some(entry.clone())
    }

    fn release_settlement(&self, id: &str) {
        if let Some(entry) = self.lock().entries.get_mut(id) {
            entry.settled = false;
        }
    }
}

/// Remembers a response the gateway just submitted. `settled` is true when the submission
/// reply already carried the final usage.
pub(crate) fn remember(
    state: &GatewayState,
    submit: &BackgroundSubmit,
    id: &str,
    endpoint: &str,
    model: &str,
    billed_input: u64,
    settled: bool,
) {
    state.background.insert(
        id.to_string(),
        BackgroundEntry {
            owner: submit.owner.clone(),
            endpoint: endpoint.to_string(),
            model: model.to_string(),
            billed_input,
            settled,
        },
    );
}

/// True for a response status the provider will not change again.
pub(crate) fn is_stopped(status: &str) -> bool {
    matches!(
        status,
        "completed" | "failed" | "incomplete" | "cancelled" | "canceled"
    )
}

/// A response id as OpenAI issues them: letters, digits, `_` and `-`.
fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The query of a retrieve: only the parameters the Responses API documents, checked, so the
/// client cannot add anything else to the upstream URL. Returns the query to forward and
/// whether it asks for a stream.
fn retrieve_query(raw: Option<&str>) -> Result<(String, bool), GatewayError> {
    let bad = |what: String| GatewayError::BadRequest(what);
    let mut out = Vec::new();
    let mut stream = false;
    for pair in raw.unwrap_or_default().split('&').filter(|p| !p.is_empty()) {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let plain = key
            .replace("%5B", "[")
            .replace("%5b", "[")
            .replace("%5D", "]")
            .replace("%5d", "]");
        match plain.as_str() {
            "stream" => match value {
                "true" => stream = true,
                "false" => {}
                _ => return Err(bad("`stream` must be `true` or `false`".into())),
            },
            "starting_after" => {
                if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(bad("`starting_after` must be a sequence number".into()));
                }
            }
            "include" | "include[]" | "include_obfuscation" => {
                if !value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'%'))
                {
                    return Err(bad(format!("`{plain}` has an invalid value")));
                }
            }
            _ => {
                return Err(bad(format!(
                    "the query parameter `{plain}` is not supported"
                )));
            }
        }
        out.push(pair.to_string());
    }
    Ok((out.join("&"), stream))
}

/// Looks up the response for the caller and prepares the call to its endpoint.
struct FollowUp {
    id: String,
    key: Option<VirtualKeyConfig>,
    entry: BackgroundEntry,
    ctx: CallContext,
    trace: TraceContext,
}

fn follow_up(
    state: &GatewayState,
    headers: &HeaderMap,
    id: String,
) -> Result<FollowUp, GatewayError> {
    let key = authenticate(state, headers)?;
    let unknown = || {
        GatewayError::NotFound(format!(
            "no background response `{id}` is known to this gateway for this key: it serves only responses it submitted since it started"
        ))
    };
    if !valid_id(&id) {
        return Err(unknown());
    }
    let owner = key.as_ref().map(|k| k.id.as_str());
    let entry = state.background.get(&id, owner).ok_or_else(unknown)?;
    if let Some(k) = &key
        && !k.allowed_endpoints.is_empty()
        && !k.allowed_endpoints.iter().any(|e| e == &entry.endpoint)
    {
        return Err(GatewayError::Forbidden(format!(
            "virtual key `{}` is not permitted on endpoint `{}`",
            k.id, entry.endpoint
        )));
    }
    if !state
        .client
        .endpoints()
        .get(&entry.endpoint)
        .is_some_and(|ep| ep.raw.is_some())
    {
        return Err(unknown());
    }
    let trace = TraceContext::from_headers(headers);
    let ctx = CallContext::pinned(entry.endpoint.clone(), entry.model.clone())
        .with_request_id(next_request_id())
        .with_traceparent(trace.traceparent())
        .with_cancel(state.shutdown.child_token());
    Ok(FollowUp {
        id,
        key,
        entry,
        ctx,
        trace,
    })
}

/// Bills the final usage of a stopped response once, as the usage the provider reports less the
/// input billed at submission. Does nothing for a response that has not stopped, reports no
/// usage or was already billed.
async fn settle_completion(state: &Arc<GatewayState>, call: &FollowUp, response: &Value) {
    let stopped = response
        .get("status")
        .and_then(Value::as_str)
        .is_some_and(is_stopped);
    if !stopped || !response.get("usage").is_some_and(Value::is_object) {
        return;
    }
    let Some(mut usage) = parse_usage(IngressDialect::OpenResponses.wire_protocol(), response)
    else {
        return;
    };
    let Some(entry) = state.background.claim_settlement(&call.id) else {
        return;
    };
    usage.input_tokens = usage.input_tokens.saturating_sub(entry.billed_input);
    if let Some(cached) = usage.cached_input_tokens.as_mut() {
        *cached = (*cached).min(usage.input_tokens);
    }
    let plan = MeterPlan {
        operation: "chat",
        dialect_label: IngressDialect::OpenResponses.as_str(),
        request_model: entry.model.clone(),
        endpoint_hint: entry.endpoint.clone(),
        input_estimate: 0,
        max_output_tokens: 0,
        all_free: false,
        free: false,
        passthrough: true,
        stream: false,
        mode: RequestedMode::default(),
    };
    let req_id = call.ctx.request_id.clone();
    let result = async {
        let mut meter = Meter::begin_completion(
            state,
            call.key.clone(),
            req_id.clone(),
            call.trace.clone(),
            plan,
        )
        .await?;
        meter.dispatched().await?;
        meter
            .settle(Outcome {
                endpoint: entry.endpoint.clone(),
                response_model: response_model_of(IngressDialect::OpenResponses, response),
                usage,
                cost: None,
                status: 200,
                response_id: Some(call.id.clone()),
                finish_reasons: response
                    .get("status")
                    .and_then(Value::as_str)
                    .map(|s| vec![s.to_string()])
                    .unwrap_or_default(),
                ..Default::default()
            })
            .await
    }
    .await;
    if let Err(err) = result {
        state.background.release_settlement(&call.id);
        tracing::error!(request_id = %req_id, error = %err, "failed settling a background response");
    }
}

/// Marks the response as billed when a stream or submission already settled its final usage.
pub(crate) fn mark_settled(state: &GatewayState, id: &str) {
    state.background.claim_settlement(id);
}

/// `GET /v1/responses/{id}`: retrieves a background response, or with `stream=true` replays its
/// event stream (after `starting_after`).
pub(super) async fn get_response(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let call = follow_up(&state, &headers, id)?;
    let (query, stream) = retrieve_query(query.as_deref())?;
    let mut path = format!("/responses/{}", call.id);
    if !query.is_empty() {
        path.push('?');
        path.push_str(&query);
    }
    let req = RawHttpRequest {
        method: http::Method::GET,
        relative_path: path,
        headers: Vec::new(),
        body: None,
    };
    if stream {
        relay_stream(state, call, req).await
    } else {
        relay_unary(state, call, req).await
    }
}

/// `POST /v1/responses/{id}/cancel`.
pub(super) async fn cancel_response(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let call = follow_up(&state, &headers, id)?;
    let req = RawHttpRequest {
        method: http::Method::POST,
        relative_path: format!("/responses/{}/cancel", call.id),
        headers: Vec::new(),
        body: None,
    };
    relay_unary(state, call, req).await
}

async fn relay_unary(
    state: Arc<GatewayState>,
    call: FollowUp,
    req: RawHttpRequest,
) -> Result<Response, GatewayError> {
    let raw = until_shutdown(
        &state,
        state.client.send_raw(&call.ctx, &call.entry.endpoint, req),
    )
    .await
    .map_err(|err| {
        if matches!(err, connectllm_core::LlmError::Cancelled) && state.shutdown.is_cancelled() {
            GatewayError::ShuttingDown
        } else {
            GatewayError::Upstream(err)
        }
    })?;
    let success = (200..300).contains(&raw.status);
    if success && let Ok(value) = serde_json::from_slice::<Value>(&raw.body) {
        settle_completion(&state, &call, &value).await;
    }
    let mut resp = Response::new(Body::from(raw.body));
    *resp.status_mut() = StatusCode::from_u16(raw.status).unwrap_or(StatusCode::BAD_GATEWAY);
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    relay_upstream_headers(&raw.headers, !success, resp.headers_mut());
    resp.headers_mut()
        .insert("x-connectllm-passthrough", HeaderValue::from_static("true"));
    Ok(resp)
}

async fn relay_stream(
    state: Arc<GatewayState>,
    call: FollowUp,
    req: RawHttpRequest,
) -> Result<Response, GatewayError> {
    let raw = until_shutdown(
        &state,
        state
            .client
            .send_raw_stream(&call.ctx, &call.entry.endpoint, req),
    )
    .await
    .map_err(|err| {
        if matches!(err, connectllm_core::LlmError::Cancelled) && state.shutdown.is_cancelled() {
            GatewayError::ShuttingDown
        } else {
            GatewayError::Upstream(err)
        }
    })?;
    let status = StatusCode::from_u16(raw.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let sse = (200..300).contains(&raw.status);
    let upstream_headers = raw.headers;
    let mut upstream = raw.stream;
    let cancel = CancelOnDrop(call.ctx.cancel.clone());
    let shutdown = state.shutdown.clone();
    let idle = state.limits.request_timeout;
    let relayed = {
        let state = state.clone();
        async_stream::stream! {
            let _cancel = cancel;
            let mut sniffer = SseParser::default();
            let mut last: Option<Value> = None;
            loop {
                match next_or_stop(&shutdown, idle, upstream.next()).await {
                    Ok(Some(Ok(bytes))) => {
                        if sse && let Ok(frames) = sniffer.push_bytes(&bytes) {
                            for frame in frames {
                                if let Ok(v) = serde_json::from_str::<Value>(frame.data.trim())
                                    && matches!(
                                        v["type"].as_str(),
                                        Some("response.completed" | "response.incomplete" | "response.failed")
                                    )
                                    && let Some(r) = v.get("response")
                                {
                                    last = Some(r.clone());
                                }
                            }
                        }
                        yield Ok::<Bytes, std::io::Error>(bytes);
                    }
                    Ok(Some(Err(err))) => {
                        yield Err(std::io::Error::other(err.to_string()));
                        break;
                    }
                    Ok(None) | Err(StreamStop::Idle | StreamStop::Shutdown) => break,
                }
            }
            if let Some(response) = last {
                settle_completion(&state, &call, &response).await;
            }
        }
    };
    let mut resp = Response::new(Body::from_stream(relayed));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static(if sse {
            "text/event-stream"
        } else {
            "application/json"
        }),
    );
    relay_upstream_headers(&upstream_headers, !sse, resp.headers_mut());
    resp.headers_mut()
        .insert("x-connectllm-passthrough", HeaderValue::from_static("true"));
    Ok(resp)
}
