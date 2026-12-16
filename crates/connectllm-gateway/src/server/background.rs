//! OpenAI Responses background mode: submission bookkeeping and the follow-up endpoints.
//!
//! A `background: true` request is passed through to a native OpenAI Responses endpoint like any
//! other. The gateway then remembers which key submitted the response and which endpoint holds
//! it, so `GET /v1/responses/{id}` (retrieve, or stream again with `stream=true` and
//! `starting_after`) and `POST /v1/responses/{id}/cancel` can be forwarded to that same
//! endpoint. A key can only reach its own responses.
//!
//! The queued reply carries no usage, so the submission is billed at the input estimate. The
//! first retrieval, cancellation or stream that shows the response stopped with usage bills
//! the rest of it.
//!
//! The records live in the ledger database, so they survive a restart. Each keeps what has
//! been billed for its response so far, in tokens and microdollars. A unary submission is
//! remembered in the transaction that bills it; a streamed one as soon as the stream shows its
//! id, before the client sees it, with nothing billed yet. Every later event for the response
//! (the submitting stream's own, when it ends or the client leaves, and each follow-up that
//! sees the final usage) carries the whole usage it knows of. The ledger bills only what the
//! record does not hold yet and updates the record in the same transaction, so the order in
//! which connections report, a restart or a crash cannot bill the same usage twice. Once the
//! final usage is billed nothing more is: the submitting stream then writes a zero event,
//! which still settles its reservation, and a follow-up writes nothing. An estimate billed for
//! a stream the client left is topped up to the final usage, never lowered; where it was
//! higher, the estimate stands. The ledger keeps the newest [`BACKGROUND_MAX_RECORDS`] records, none older than
//! [`BACKGROUND_MAX_AGE_MS`]. A gateway on an in-memory ledger forgets them when it stops.

use super::{
    CancelOnDrop, GatewayState, StreamStop, authenticate, next_or_stop, next_request_id,
    relay_upstream_headers, until_shutdown,
};
use crate::auth::VirtualKeyConfig;
use crate::dialects::IngressDialect;
use crate::error::GatewayError;
#[cfg(doc)]
use crate::ledger::{BACKGROUND_MAX_AGE_MS, BACKGROUND_MAX_RECORDS};
use crate::ledger::{BackgroundRecord, BackgroundWrite, Billed};
use crate::metering::{Meter, MeterPlan, Outcome, RequestedMode, now_ms, response_model_of};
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
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

/// Who submitted a background request, carried from routing to the response relay.
#[derive(Debug, Clone)]
pub(crate) struct BackgroundSubmit {
    pub owner: Option<String>,
}

/// The background responses whose final usage this process is billing now. The ledger decides
/// whether a response is settled; this only keeps two follow-ups of one response from both
/// starting to bill it.
#[derive(Default)]
pub(crate) struct BackgroundRegistry {
    settling: Mutex<HashSet<String>>,
}

impl BackgroundRegistry {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashSet<String>> {
        self.settling.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Takes the right to bill `id`'s final usage; false while another call holds it.
    fn claim(&self, id: &str) -> bool {
        self.lock().insert(id.to_string())
    }

    fn release(&self, id: &str) {
        self.lock().remove(id);
    }
}

/// The record of a response the gateway just submitted, with nothing billed yet. `settled` is
/// true when the submission reply already carried the final usage.
pub(crate) fn record(
    submit: &BackgroundSubmit,
    id: &str,
    endpoint: &str,
    model: &str,
    settled: bool,
) -> BackgroundRecord {
    BackgroundRecord {
        id: id.to_string(),
        owner: submit.owner.clone(),
        endpoint: endpoint.to_string(),
        model: model.to_string(),
        billed: Billed::default(),
        settled,
        created_ms: now_ms(),
        stream_request: None,
    }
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
    entry: BackgroundRecord,
    ctx: CallContext,
    trace: TraceContext,
}

async fn follow_up(
    state: &GatewayState,
    headers: &HeaderMap,
    id: String,
) -> Result<FollowUp, GatewayError> {
    let key = authenticate(state, headers)?;
    let unknown = || {
        GatewayError::NotFound(format!(
            "no background response `{id}` is known to this gateway for this key: it serves only responses it submitted, for as long as its ledger keeps them"
        ))
    };
    if !valid_id(&id) {
        return Err(unknown());
    }
    let owner = key.as_ref().map(|k| k.id.as_str());
    let entry = state
        .ledger
        .background_response(&id)
        .await?
        .filter(|e| e.owner.as_deref() == owner)
        .ok_or_else(unknown)?;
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

/// Bills the final usage of a stopped response once: the ledger bills what it has not billed
/// for the response yet. Does nothing for a response that has not stopped, reports no usage or
/// was already settled.
async fn settle_completion(state: &Arc<GatewayState>, call: &FollowUp, response: &Value) {
    let stopped = response
        .get("status")
        .and_then(Value::as_str)
        .is_some_and(is_stopped);
    if !stopped || !response.get("usage").is_some_and(Value::is_object) {
        return;
    }
    let Some(usage) = parse_usage(IngressDialect::OpenResponses.wire_protocol(), response) else {
        return;
    };
    if call.entry.settled || !state.background.claim(&call.id) {
        return;
    }
    // Another follow-up may have settled it since this one looked it up.
    let entry = match state.ledger.background_response(&call.id).await {
        Ok(Some(entry)) if !entry.settled => entry,
        Ok(_) => {
            state.background.release(&call.id);
            return;
        }
        Err(err) => {
            state.background.release(&call.id);
            tracing::error!(error = %err, "failed reading a background response record");
            return;
        }
    };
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
                // The ledger bills only what it has not billed yet, in the same transaction.
                background: Some(BackgroundWrite::Settle(call.id.clone())),
                ..Default::default()
            })
            .await
    }
    .await;
    state.background.release(&call.id);
    match result {
        Ok(true) => {}
        Ok(false) => {
            tracing::info!(request_id = %req_id, "background response had nothing left to bill")
        }
        Err(err) => {
            tracing::error!(request_id = %req_id, error = %err, "failed settling a background response")
        }
    }
}

/// `GET /v1/responses/{id}`: retrieves a background response, or with `stream=true` replays its
/// event stream (after `starting_after`).
pub(super) async fn get_response(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let call = follow_up(&state, &headers, id).await?;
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
    let call = follow_up(&state, &headers, id).await?;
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
