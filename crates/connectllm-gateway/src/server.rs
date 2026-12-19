use crate::auth::{VirtualKeyConfig, VirtualKeyStore, is_sha256_hex};
use crate::config::EndpointConfig;
use crate::config::ServerLimits;
use crate::dialects::{
    IngressDialect, NativeStreamTail, ParsedIngressRequest, SseDialectRenderer,
    anthropic_messages_value, envelope, gemini_generate_value, open_responses_value,
    openai_chat_value, render_response,
};
mod background;
#[cfg(feature = "response-cache")]
mod cache;
use crate::error::{ErrorDialect, ErrorShape, GatewayError};
use crate::ledger::{AuditLedger, BackgroundWrite, LedgerError, VerifyMode};
use crate::metering::{
    BudgetBook, Meter, MeterPlan, Outcome, RequestedMode, StreamMeter, estimate_chat_input_tokens,
    estimate_text_tokens, max_output_tokens, observe_sse_event, response_model_of, settled_usage,
};
use crate::otel::{EndpointTelemetry, GatewayMetrics, OtlpExporter, TraceContext};
use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use background::BackgroundSubmit;
use bytes::Bytes;
use connectllm_core::{
    CallContext, CancellationToken, ChatRequest, EmbeddingRequest, ModelPricing, RawHttpRequest,
    RerankRequest, SmartStrategy, StreamEvent, TokenCountRequest, TokenCountResponse, Usage,
};
use connectllm_engine::ewma::parse_virtual_route;
use connectllm_engine::pii::{PiiKind, PiiPolicy, PiiScanner};
use connectllm_engine::protocols::SseParser;
use connectllm_engine::protocols::parse_usage;
use connectllm_engine::{Client, EndpointEntry};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(crate) type ModelCache = Arc<RwLock<Option<(Instant, Vec<Value>)>>>;

struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Everything a running gateway shares between requests.
///
/// Build one with [`GatewayState::new`], adjust the public fields, then pass it to
/// [`build_router`], [`serve`] or [`serve_listener`] in an [`Arc`].
pub struct GatewayState {
    /// The engine client that routes and runs every upstream call.
    pub client: Client,
    /// Virtual keys and their rate windows.
    pub keys: Arc<VirtualKeyStore>,
    /// Audit and spend ledger; every metered request is recorded here.
    pub ledger: Arc<AuditLedger>,
    /// Counters served on `/metrics`.
    pub metrics: Arc<GatewayMetrics>,
    /// Exporter for `gen_ai` spans. `None` (the default) exports nothing.
    pub otlp: Option<Arc<OtlpExporter>>,
    /// Endpoint id that requests without an `x-connectllm-endpoint` header are pinned to.
    /// `None` (the default) routes local-first across every endpoint the key allows.
    pub default_endpoint: Option<String>,
    /// Require a virtual key even when none are configured. Auth is always required when keys
    /// exist, whatever this says.
    pub require_auth: bool,
    /// What to do with requests that contain PII. Defaults to
    /// [`PiiPolicy::PinToLocalOrZdr`].
    pub pii_policy: PiiPolicy,
    /// Forward a request's raw body when it resolves to a single endpoint that speaks the same
    /// dialect. Defaults to `true`.
    pub enable_passthrough: bool,
    /// Reject chat requests that cannot be relayed in their native dialect.
    pub require_native_chat: bool,
    /// Allow per-key exact response reuse for explicitly opted-in, pinned text requests.
    #[cfg(feature = "response-cache")]
    pub enable_response_cache: bool,
    #[cfg(feature = "response-cache")]
    responses: cache::Cache,
    /// Body size, timeout and concurrency limits. Defaults to [`ServerLimits::default`].
    pub limits: ServerLimits,
    pub(crate) model_cache: ModelCache,
    /// How long a `/v1/models` listing is cached. Defaults to 30 seconds.
    pub model_cache_ttl: Duration,
    /// Minimum time between upstream listings forced by `/v1/models?live=true`. Defaults to
    /// 10 seconds.
    pub live_models_min_interval: Duration,
    /// SHA-256 of a bearer token that may read `/metrics`.
    pub metrics_token_sha256: Option<String>,
    /// Price for models missing from the catalog.
    pub fallback_pricing: Option<ModelPricing>,
    /// Betas the operator accepts the cost risk of. Pass-through forwards `anthropic-beta` as
    /// sent, but refuses the code execution and skills betas unless listed here. See
    /// [`GatewayConfig::anthropic_beta_allowlist`](crate::GatewayConfig).
    pub anthropic_beta_allowlist: Vec<String>,
    pub(crate) budgets: BudgetBook,
    pub(crate) endpoint_telemetry: HashMap<String, EndpointTelemetry>,
    /// Cancelled when in-flight work must stop for shutdown; every call's context is a child.
    pub(crate) shutdown: CancellationToken,
    body_budget: Arc<Semaphore>,
    model_refresh: tokio::sync::Mutex<()>,
}

impl GatewayState {
    /// State with the given client, keys and ledger and the defaults listed on each field.
    /// `require_auth` starts `true` exactly when `keys` is not empty.
    pub fn new(client: Client, keys: VirtualKeyStore, ledger: AuditLedger) -> Self {
        let require_auth = !keys.is_empty();
        Self {
            client,
            keys: Arc::new(keys),
            ledger: Arc::new(ledger),
            metrics: Arc::new(GatewayMetrics::default()),
            otlp: None,
            default_endpoint: None,
            require_auth,
            pii_policy: PiiPolicy::PinToLocalOrZdr,
            enable_passthrough: true,
            require_native_chat: false,
            #[cfg(feature = "response-cache")]
            enable_response_cache: false,
            #[cfg(feature = "response-cache")]
            responses: cache::Cache::default(),
            limits: ServerLimits::default(),
            model_cache: Arc::new(RwLock::new(None)),
            model_cache_ttl: Duration::from_secs(30),
            live_models_min_interval: Duration::from_secs(10),
            metrics_token_sha256: None,
            fallback_pricing: None,
            anthropic_beta_allowlist: Vec::new(),
            budgets: BudgetBook::default(),
            endpoint_telemetry: HashMap::new(),
            shutdown: CancellationToken::new(),
            body_budget: Arc::new(Semaphore::new(128 * 1024 * 1024)),
            model_refresh: tokio::sync::Mutex::new(()),
        }
    }

    /// Records each configured endpoint's provider and upstream host for telemetry
    /// (`gen_ai.provider.name`, `server.address`, `server.port`). Endpoints not described here
    /// report a provider derived from their wire protocol and no server attributes.
    pub fn describe_endpoints(&mut self, endpoints: &[EndpointConfig]) {
        for ep in endpoints {
            self.endpoint_telemetry
                .insert(ep.id.clone(), EndpointTelemetry::from_config(ep));
        }
    }

    /// Cancels every in-flight call and stream. Streams end with an error event and every call
    /// is settled in the ledger with the usage seen so far (status 503). [`serve_listener`] does
    /// this when the shutdown drain time runs out; embedders that mount [`build_router`] call it
    /// before flushing the ledger. Requests that start afterwards are cancelled at once.
    pub fn cancel_in_flight(&self) {
        self.shutdown.cancel();
    }

    fn auth_required(&self) -> bool {
        self.require_auth || !self.keys.is_empty()
    }
}

/// Builds the gateway's axum [`Router`] with every route, the concurrency and timeout limits,
/// and, when no virtual keys are configured, the loopback-`Host` and JSON content-type guards.
///
/// `/healthz` and `/readyz` bypass the limits and guards. Embedders must restrict keyless
/// listeners to loopback, enforce connection limits and write timeouts, and on shutdown call
/// [`GatewayState::cancel_in_flight`] once their drain time is up and then flush the ledger.
/// [`serve_listener`] handles these steps for standalone deployments.
pub fn build_router(state: Arc<GatewayState>) -> Router {
    let limiter = Arc::new(RequestLimiter {
        permits: Arc::new(Semaphore::new(state.limits.max_concurrent_requests)),
        request_timeout: state.limits.request_timeout,
    });
    Router::new()
        .route("/metrics", get(get_metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/embeddings", post(post_embeddings))
        .route("/v1/rerank", post(post_rerank))
        .route("/v1/responses", post(post_open_responses))
        .route("/v1/responses/{id}", get(background::get_response))
        .route(
            "/v1/responses/{id}/cancel",
            post(background::cancel_response),
        )
        .route(
            "/v1/responses/input_tokens",
            post(post_open_responses_input_tokens),
        )
        .route("/v1/chat/completions", post(post_openai_chat))
        .route("/v1/messages", post(post_anthropic_messages))
        .route(
            "/v1/messages/count_tokens",
            post(post_anthropic_count_tokens),
        )
        .route("/v1beta/models/{model_action}", post(post_gemini))
        .route("/v1/admin/ledger", get(admin_ledger))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            keyless_guard,
        ))
        .layer(axum::middleware::from_fn_with_state(
            limiter,
            limit_requests,
        ))
        .layer(axum::middleware::from_fn(shape_errors))
        // Health checks bypass the request limit and the keyless guard.
        .route("/healthz", get(healthz))
        .route(
            "/readyz",
            get(|State(s): State<Arc<GatewayState>>| async move {
                let ok = s.ledger.healthy()
                    && (!s.auth_required() || s.keys.has_enabled_key())
                    && !s.client.endpoints().is_empty();
                (
                    if ok {
                        StatusCode::OK
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE
                    },
                    Json(json!({"ready":ok,"ledger_backlog":s.ledger.backlog()})),
                )
            }),
        )
        .with_state(state)
}

/// Binds `addr` and serves until Ctrl-C or Unix SIGTERM.
///
/// Refuses to bind a non-loopback address when no virtual keys are configured.
pub async fn serve(addr: SocketAddr, state: Arc<GatewayState>) -> Result<(), String> {
    if state.keys.is_empty() && !addr.ip().is_loopback() {
        return Err(format!(
            "refusing to serve on non-loopback address `{addr}` without virtual keys; \
             configure [[virtual_keys]] or bind to 127.0.0.1 / [::1]"
        ));
    }
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|err| format!("failed binding gateway to `{addr}`: {err}"))?;
    serve_listener(listener, state, async {
        #[cfg(unix)]
        if let Ok(mut term) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            tokio::select! {_=term.recv()=>{},_=tokio::signal::ctrl_c()=>{}}
            return;
        }
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}

/// Serves HTTP/1.1 on an already-bound listener until `shutdown` resolves.
///
/// Each connection gets a header-read timeout (which also bounds idle keep-alive time) and a
/// response write timeout (a client that stops reading is disconnected and its stream settled
/// as abandoned), and the number of open connections is capped.
///
/// After `shutdown` resolves, the listener closes and in-flight requests get
/// [`ServerLimits::shutdown_drain`] to finish. Whatever is still running is then cancelled:
/// streams end with an error event, and every call is settled in the ledger with the usage seen
/// so far (status 503). Connections that do not close within a few seconds more are dropped,
/// which settles their calls the same way. The ledger is flushed last; only a failed flush is an
/// error.
pub async fn serve_listener(
    listener: tokio::net::TcpListener,
    state: Arc<GatewayState>,
    shutdown: impl Future<Output = ()>,
) -> Result<(), String> {
    use hyper_util::rt::{TokioIo, TokioTimer};
    use hyper_util::server::graceful::GracefulShutdown;
    use hyper_util::service::TowerToHyperService;

    if state.keys.is_empty()
        && !listener
            .local_addr()
            .map_err(|e| e.to_string())?
            .ip()
            .is_loopback()
    {
        return Err("refusing non-loopback listener without virtual keys".into());
    }
    let limits = state.limits.clone();
    let ledger = state.ledger.clone();
    let shared = state.clone();
    let app = build_router(state);
    let connections = Arc::new(Semaphore::new(limits.max_connections));
    let graceful = GracefulShutdown::new();
    let mut tasks = tokio::task::JoinSet::new();
    let mut http = hyper::server::conn::http1::Builder::new();
    http.timer(TokioTimer::new())
        .header_read_timeout(limits.header_read_timeout);
    tokio::pin!(shutdown);

    loop {
        while tasks.try_join_next().is_some() {}
        let permit = tokio::select! {
            permit = connections.clone().acquire_owned() => match permit {
                Ok(p) => p,
                Err(_) => break,
            },
            () = &mut shutdown => break,
        };
        let stream = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((stream, _peer)) => stream,
                Err(err) => {
                    // Usually EMFILE or ECONNABORTED; back off instead of spinning.
                    tracing::warn!(error = %err, "accept failed");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            },
            () = &mut shutdown => break,
        };
        let _ = stream.set_nodelay(true);
        let io = WriteTimeoutIo::new(stream, limits.response_write_timeout);
        let conn = http.serve_connection(TokioIo::new(io), TowerToHyperService::new(app.clone()));
        let conn = graceful.watch(conn);
        tasks.spawn(async move {
            if let Err(err) = conn.await {
                tracing::debug!(error = %err, "connection closed with error");
            }
            drop(permit);
        });
    }
    drop(listener);
    let drained = graceful.shutdown();
    tokio::pin!(drained);
    if tokio::time::timeout(limits.shutdown_drain, &mut drained)
        .await
        .is_err()
    {
        tracing::warn!(
            drain = ?limits.shutdown_drain,
            "in-flight requests outlived the shutdown drain; cancelling and settling them"
        );
        shared.cancel_in_flight();
        if tokio::time::timeout(SHUTDOWN_SETTLE_GRACE, &mut drained)
            .await
            .is_err()
        {
            // Dropping a connection drops its response body, which settles the call.
            tracing::warn!("closing connections that did not finish after cancellation");
            tasks.abort_all();
        }
    }
    while tasks.join_next().await.is_some() {}
    drop(shared);
    ledger
        .flush()
        .await
        .map_err(|e| format!("audit ledger flush failed: {e}"))
}

/// Time cancelled requests get to settle and close before their connections are dropped.
const SHUTDOWN_SETTLE_GRACE: Duration = Duration::from_secs(5);

/// A client connection whose writes fail once one has waited `timeout` on a client that is not
/// reading, so a stalled reader cannot hold a stream and its permits forever.
struct WriteTimeoutIo {
    inner: tokio::net::TcpStream,
    timeout: Duration,
    stalled: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl WriteTimeoutIo {
    fn new(inner: tokio::net::TcpStream, timeout: Duration) -> Self {
        Self {
            inner,
            timeout,
            stalled: None,
        }
    }

    /// Passes a ready result through and resets the timer; on `Pending`, starts or checks it.
    fn guard<T>(
        &mut self,
        cx: &mut Context<'_>,
        poll: Poll<std::io::Result<T>>,
    ) -> Poll<std::io::Result<T>> {
        if poll.is_ready() {
            self.stalled = None;
            return poll;
        }
        let timeout = self.timeout;
        let timer = self
            .stalled
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(timeout)));
        match timer.as_mut().poll(cx) {
            Poll::Ready(()) => Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "client stopped reading the response",
            ))),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl tokio::io::AsyncRead for WriteTimeoutIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl tokio::io::AsyncWrite for WriteTimeoutIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let poll = Pin::new(&mut self.inner).poll_write(cx, buf);
        self.guard(cx, poll)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let poll = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        self.guard(cx, poll)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let poll = Pin::new(&mut self.inner).poll_flush(cx);
        self.guard(cx, poll)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

struct RequestLimiter {
    permits: Arc<Semaphore>,
    request_timeout: Duration,
}

/// Caps concurrent requests (streams count until their body ends) and the time to produce a
/// response head.
async fn limit_requests(
    State(limiter): State<Arc<RequestLimiter>>,
    req: Request,
    next: Next,
) -> Response {
    let Ok(permit) = limiter.permits.clone().try_acquire_owned() else {
        return GatewayError::Overloaded.into_response();
    };
    match tokio::time::timeout(limiter.request_timeout, next.run(req)).await {
        Ok(resp) => resp.map(|body| {
            Body::new(PermitBody {
                inner: body,
                _permit: permit,
            })
        }),
        Err(_) => GatewayError::Timeout(limiter.request_timeout).into_response(),
    }
}

/// Re-renders gateway error bodies in the error shape of the route's API, so the Anthropic and
/// Gemini SDKs can parse them. Errors are rendered in the OpenAI shape first.
async fn shape_errors(req: Request, next: Next) -> Response {
    let dialect = ErrorDialect::for_path(req.uri().path());
    let mut resp = next.run(req).await;
    if dialect != ErrorDialect::OpenAi
        && let Some(shape) = resp.extensions().get::<ErrorShape>()
    {
        let body = shape.body(dialect).to_string();
        resp.headers_mut().remove(http::header::CONTENT_LENGTH);
        *resp.body_mut() = Body::from(body);
    }
    resp
}

/// Why a relayed stream stopped before its upstream ended.
enum StreamStop {
    /// No upstream data within the request timeout.
    Idle,
    /// The gateway cancelled in-flight work for shutdown.
    Shutdown,
}

/// The next upstream item, unless the upstream stays idle past `idle` or shutdown cancels it.
async fn next_or_stop<T>(
    shutdown: &CancellationToken,
    idle: Duration,
    next: impl Future<Output = Option<T>>,
) -> Result<Option<T>, StreamStop> {
    if shutdown.is_cancelled() {
        return Err(StreamStop::Shutdown);
    }
    tokio::select! {
        biased;
        () = shutdown.cancelled() => Err(StreamStop::Shutdown),
        next = tokio::time::timeout(idle, next) => next.map_err(|_| StreamStop::Idle),
    }
}

/// Response body that holds a concurrency permit until the body is finished or dropped.
struct PermitBody {
    inner: Body,
    _permit: OwnedSemaphorePermit,
}

impl http_body::Body for PermitBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

/// Without virtual keys the gateway trusts anything that can reach it, so it must not be
/// reachable from a browser page: only loopback `Host` values (against DNS rebinding) and only
/// `application/json` POST bodies (against cross-site form and `text/plain` posts, which browsers
/// send without a CORS preflight).
async fn keyless_guard(
    State(state): State<Arc<GatewayState>>,
    req: Request,
    next: Next,
) -> Response {
    if state.keys.is_empty() {
        if let Err(err) = check_loopback_host(&req) {
            return err.into_response();
        }
        if req.method() == Method::POST && !is_json_content_type(req.headers()) {
            return GatewayError::UnsupportedMediaType(
                "POST bodies must be sent with `Content-Type: application/json`".into(),
            )
            .into_response();
        }
    }
    next.run(req).await
}

fn check_loopback_host(req: &Request) -> Result<(), GatewayError> {
    let host = match req.uri().authority() {
        Some(authority) => Some(authority.host().to_string()),
        None => match req.headers().get(http::header::HOST) {
            Some(value) => {
                let raw = value
                    .to_str()
                    .map_err(|_| GatewayError::Forbidden("invalid Host header".into()))?;
                let authority: http::uri::Authority = raw
                    .parse()
                    .map_err(|_| GatewayError::Forbidden("invalid Host header".into()))?;
                Some(authority.host().to_string())
            }
            // Browsers always send Host; a request without one is not a rebinding vector.
            None => None,
        },
    };
    match host {
        Some(host) if !is_loopback_host(&host) => Err(GatewayError::Forbidden(format!(
            "host `{host}` is not allowed: without virtual keys the gateway only answers loopback hosts"
        ))),
        _ => Ok(()),
    }
}

fn is_loopback_host(host: &str) -> bool {
    let bare = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    if bare.eq_ignore_ascii_case("localhost") {
        return true;
    }
    bare.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn is_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
}

/// Reads the whole request body within the size and time limits.
async fn read_body(state: &GatewayState, body: Body) -> Result<Bytes, GatewayError> {
    let limit = state.limits.max_body_bytes;
    // Reserve the upper bound before buffering. Unframed requests reserve the configured maximum.
    let upper = http_body::Body::size_hint(&body)
        .upper()
        .unwrap_or(limit as u64)
        .min(limit as u64);
    let permit = state
        .body_budget
        .clone()
        .try_acquire_many_owned(u32::try_from(upper).map_err(|_| GatewayError::Overloaded)?)
        .map_err(|_| GatewayError::Overloaded)?;
    struct HeldBody {
        data: Bytes,
        _permit: OwnedSemaphorePermit,
    }
    impl AsRef<[u8]> for HeldBody {
        fn as_ref(&self) -> &[u8] {
            &self.data
        }
    }

    let timeout = state.limits.body_read_timeout;
    match tokio::time::timeout(timeout, axum::body::to_bytes(body, limit)).await {
        Err(_) => Err(GatewayError::BodyTimeout(timeout)),
        Ok(Ok(data)) => Ok(Bytes::from_owner(HeldBody {
            data,
            _permit: permit,
        })),
        Ok(Err(err)) => {
            let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&err);
            while let Some(e) = source {
                if e.is::<http_body_util::LengthLimitError>() {
                    return Err(GatewayError::PayloadTooLarge { limit });
                }
                source = e.source();
            }
            Err(GatewayError::BadRequest(format!(
                "failed reading request body: {err}"
            )))
        }
    }
}

/// Authenticates from headers alone; call before reading the body.
fn authenticate(
    state: &GatewayState,
    headers: &HeaderMap,
) -> Result<Option<VirtualKeyConfig>, GatewayError> {
    if !state.auth_required() {
        return Ok(None);
    }
    state
        .keys
        .authenticate(headers)
        .cloned()
        .map(Some)
        .ok_or(GatewayError::Unauthorized)
}

fn next_request_id() -> String {
    format!(
        "gw_{}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

/// `/metrics` needs an admin key or the metrics token whenever auth is required.
async fn get_metrics(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    if state.auth_required() {
        let by_token = state.metrics_token_sha256.as_deref().is_some_and(|want| {
            VirtualKeyStore::extract_raw_key(&headers).is_some_and(|raw| {
                is_sha256_hex(want)
                    && crate::auth::sha256_hex(raw.as_bytes()).eq_ignore_ascii_case(want)
            })
        });
        if !by_token {
            let key = authenticate(&state, &headers)?;
            if !key.is_some_and(|k| k.is_admin) {
                return Err(GatewayError::Forbidden(
                    "an admin key or the metrics token is required for /metrics".into(),
                ));
            }
        }
    }
    let mut payload = state.metrics.render_prometheus();
    #[cfg(feature = "response-cache")]
    state.responses.metrics(&mut payload);
    payload.push_str(&format!(
        "\nconnectllm_ledger_queue_depth {}\nconnectllm_ledger_ready {}\n",
        state.ledger.backlog(),
        u8::from(state.ledger.healthy())
    ));
    let mut resp = Response::new(Body::from(payload));
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    Ok(resp)
}

#[derive(Debug, Default, Deserialize)]
struct ListModelsQuery {
    live: Option<bool>,
}

async fn list_models(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Query(query): Query<ListModelsQuery>,
) -> Result<Json<Value>, GatewayError> {
    let principal = authenticate(&state, &headers)?;
    let visible = |mut data: Vec<Value>| {
        if let Some(k) = &principal {
            data.retain(|v| {
                if !k.allowed_models.is_empty() && !k.allowed_models.iter().any(|m| v["id"] == *m) {
                    return false;
                }
                let Some(id) = v["endpoint"].as_str() else {
                    return k.allowed_endpoints.is_empty() && !k.require_local && !k.require_zdr;
                };
                state.client.endpoints().get(id).is_some_and(|e| {
                    (k.allowed_endpoints.is_empty() || k.allowed_endpoints.iter().any(|s| s == id))
                        && (!k.require_local || e.local)
                        && (!k.require_zdr || e.zdr)
                })
            });
        }
        Json(json!({"object":"list","data":data}))
    };
    // `live=true` may refresh more often than the cache TTL, but never more often than
    // `live_models_min_interval`, and only one refresh runs at a time.
    let max_age = if query.live == Some(true) {
        state.live_models_min_interval
    } else {
        state.model_cache_ttl
    };
    if let Some(data) = cached_models(&state, max_age).await {
        return Ok(visible(data));
    }
    let _refresh = state.model_refresh.lock().await;
    if let Some(data) = cached_models(&state, max_age).await {
        return Ok(visible(data));
    }
    let data = fetch_models(&state).await;
    *state.model_cache.write().await = Some((Instant::now(), data.clone()));
    Ok(visible(data))
}

async fn cached_models(state: &GatewayState, max_age: Duration) -> Option<Vec<Value>> {
    let guard = state.model_cache.read().await;
    guard
        .as_ref()
        .filter(|(at, _)| at.elapsed() < max_age)
        .map(|(_, data)| data.clone())
}

async fn fetch_models(state: &GatewayState) -> Vec<Value> {
    let ctx = CallContext::smart(SmartStrategy::Fastest);
    let live_by_endpoint = state.client.list_all_models(&ctx).await;

    let mut seen_ids = HashSet::new();
    let mut data: Vec<Value> = Vec::new();

    for (endpoint, result) in live_by_endpoint {
        let Ok(models) = result else { continue };
        for m in models {
            seen_ids.insert(m.id.clone());
            let mut item = json!({
                "id": m.id,
                "object": "model",
                "endpoint": endpoint,
                "owned_by": m.owned_by.unwrap_or_else(|| endpoint.clone()),
                "supports_chat": m.supports_chat,
                "supports_embeddings": m.supports_embeddings,
                "is_inference_profile": m.is_inference_profile,
                "local": state.client.endpoints().get(&endpoint).is_some_and(|e|e.local),
            });
            if let Some(obj) = item.as_object_mut() {
                let optional = [
                    ("display_name", m.display_name.map(|v| json!(v))),
                    ("context_window", m.context_window.map(|v| json!(v))),
                    ("max_output_tokens", m.max_output_tokens.map(|v| json!(v))),
                    ("loaded", m.loaded.map(|v| json!(v))),
                    ("quantization", m.quantization.map(|v| json!(v))),
                    ("vram_used_bytes", m.vram_used_bytes.map(|v| json!(v))),
                    ("queue_depth", m.queue_depth.map(|v| json!(v))),
                    ("supports_tools", m.supports_tools.map(|v| json!(v))),
                    ("created", m.created_at.map(|v| json!(v))),
                ];
                for (name, value) in optional {
                    if let Some(v) = value {
                        obj.insert(name.into(), v);
                    }
                }
            }
            data.push(item);
        }
    }

    let only_declared = !state.client.endpoints().is_empty()
        && state
            .client
            .endpoints()
            .values()
            .all(|ep| !ep.declared_models.is_empty());
    if only_declared {
        return data;
    }
    for m in state.client.catalog().all_models() {
        if seen_ids.insert(m.id.clone()) {
            data.push(json!({
                "id": m.id,
                "object": "model",
                "owned_by": m.provider_family,
                "context_window": m.capabilities.context_window,
                "zdr": m.zdr,
                "local": m.capabilities.local,
            }));
        }
    }
    data
}

#[derive(Debug, Default, Deserialize)]
struct AdminLedgerQuery {
    verify: Option<String>,
}

/// Ledger status. Verifies events added since the last check; `?verify=full` re-checks all.
async fn admin_ledger(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Query(query): Query<AdminLedgerQuery>,
) -> Result<Json<Value>, GatewayError> {
    let key = authenticate(&state, &headers)?;
    if state.auth_required() && !key.as_ref().is_some_and(|k| k.is_admin) {
        return Err(GatewayError::Forbidden(
            "admin virtual key required for /v1/admin/ledger".into(),
        ));
    }
    let mode = match query.verify.as_deref() {
        None | Some("incremental") => VerifyMode::Incremental,
        Some("full") => VerifyMode::Full,
        Some(other) => {
            return Err(GatewayError::BadRequest(format!(
                "unknown verify mode `{other}`; use `full` or `incremental`"
            )));
        }
    };
    let body = match state.ledger.verified_summary(mode).await {
        Ok((status, keys)) => json!({
            "event_count": status.event_count,
            "chain_valid": true,
            "verify_mode": if mode == VerifyMode::Full { "full" } else { "incremental" },
            "verified_events": status.event_count,
            "newly_verified": status.newly_verified,
            "head_seq": status.head.seq,
            "head_hash": status.head.entry_hash,
            "keys": keys,
        }),
        Err(LedgerError::ChainBroken(reason)) => json!({
            "chain_valid": false,
            "chain_error": reason,
            "keys": [],
        }),
        Err(err) => return Err(err.into()),
    };
    Ok(Json(body))
}

/// Which capability an auxiliary route needs from an endpoint.
#[derive(Clone, Copy)]
enum Capability {
    Chat,
    Embeddings,
    Rerank,
    TokenCount,
}

impl Capability {
    fn supported_by(self, ep: &EndpointEntry) -> bool {
        match self {
            Self::Chat => ep.chat.is_some(),
            Self::Embeddings => ep.embeddings.is_some(),
            Self::Rerank => ep.rerank.is_some(),
            Self::TokenCount => ep.token_count.is_some(),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embeddings => "embeddings",
            Self::Rerank => "rerank",
            Self::TokenCount => "token_count",
        }
    }
}

/// Where a call goes, after key and PII policy.
struct Route {
    effective_model: String,
    ctx: CallContext,
    /// The gateway span for this request; its `traceparent` is already on `ctx`.
    trace: TraceContext,
    endpoint_hint: String,
    all_free: bool,
    /// The route must not retain data: the key, a virtual route or the PII policy asked for ZDR.
    require_zdr: bool,
    /// Set for a background Responses submission.
    background: Option<BackgroundSubmit>,
    #[cfg(feature = "response-cache")]
    cache_access: Option<cache::Access>,
}

/// Applies the key's model and endpoint allowlists and the local/ZDR requirements, and builds
/// the routing context.
fn resolve_route(
    state: &GatewayState,
    key: Option<&VirtualKeyConfig>,
    headers: &HeaderMap,
    raw_model: &str,
    mut pii: PiiRouting,
    capability: Capability,
    req_id: &str,
) -> Result<Route, GatewayError> {
    let route = parse_virtual_route(raw_model);
    if let Some(r) = &route {
        pii.force_local |= r.require_local;
        pii.force_zdr |= r.require_zdr;
    }
    let effective_model = route
        .and_then(|v| v.base_model)
        .unwrap_or_else(|| raw_model.to_string());

    if let Some(k) = key {
        if !k.allowed_models.is_empty()
            && !k
                .allowed_models
                .iter()
                .any(|m| m == &effective_model || m == raw_model)
        {
            return Err(GatewayError::Forbidden(format!(
                "virtual key `{}` is not permitted to access `{effective_model}`",
                k.id
            )));
        }
        pii.force_local |= k.require_local;
        pii.force_zdr |= k.require_zdr;
    }
    let key_allows = |ep_id: &str| {
        key.is_none_or(|k| {
            k.allowed_endpoints.is_empty() || k.allowed_endpoints.iter().any(|e| e == ep_id)
        })
    };

    let explicit_ep = headers
        .get("x-connectllm-endpoint")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);

    let (ctx, endpoint_hint, all_free) = if let Some(ep_id) =
        explicit_ep.as_ref().or(state.default_endpoint.as_ref())
    {
        if !key_allows(ep_id) {
            return Err(GatewayError::Forbidden(format!(
                "virtual key `{}` is not permitted on endpoint `{ep_id}`",
                key.map(|k| k.id.as_str()).unwrap_or_default()
            )));
        }
        let ep = state
            .client
            .endpoints()
            .get(ep_id)
            .ok_or_else(|| GatewayError::BadRequest("unknown endpoint".into()))?;
        {
            if !state.client.accepts_model(&ep.id, &effective_model) {
                return Err(GatewayError::BadRequest(format!(
                    "model `{effective_model}` not declared on endpoint `{ep_id}`"
                )));
            }
            if pii.force_local && !ep.local {
                return Err(GatewayError::Forbidden(format!(
                    "endpoint `{ep_id}` violates local-only policy"
                )));
            }
            if pii.force_zdr && !ep.zdr {
                return Err(GatewayError::Forbidden(format!(
                    "endpoint `{ep_id}` violates ZDR policy"
                )));
            }
        }
        (
            CallContext::pinned(ep_id.clone(), effective_model.clone()),
            ep_id.clone(),
            !ep.billable(),
        )
    } else {
        let mut fallback = Vec::new();
        let mut all_free = true;
        for (id, ep) in state.client.endpoints() {
            if !state.client.accepts_model(&ep.id, &effective_model) {
                continue;
            }
            if !capability.supported_by(ep) || !key_allows(id) {
                continue;
            }
            if (pii.force_local && !ep.local) || (pii.force_zdr && !ep.zdr) {
                continue;
            }
            all_free &= !ep.billable();
            fallback.push((id.clone(), effective_model.clone()));
        }
        if fallback.is_empty() {
            return Err(GatewayError::Forbidden(format!(
                "no configured {} endpoint satisfies virtual key and ZDR/local policy constraints",
                capability.label()
            )));
        }
        let hint = fallback[0].0.clone();
        (
            CallContext::smart(SmartStrategy::LocalFirst)
                .with_require_local(pii.force_local)
                .with_require_zdr(pii.force_zdr)
                .with_fallback_chain(fallback),
            hint,
            all_free,
        )
    };

    let trace = TraceContext::from_headers(headers);
    Ok(Route {
        effective_model,
        ctx: ctx
            .with_request_id(req_id.to_string())
            .with_traceparent(trace.traceparent())
            .with_cancel(state.shutdown.child_token()),
        trace,
        endpoint_hint,
        all_free,
        require_zdr: pii.force_zdr,
        background: None,
        #[cfg(feature = "response-cache")]
        cache_access: None,
    })
}

#[derive(Debug, Default, Clone, Copy)]
struct PiiRouting {
    force_local: bool,
    force_zdr: bool,
}

fn apply_pii_policy(policy: PiiPolicy, hits: &[PiiKind]) -> Result<PiiRouting, GatewayError> {
    let mut routing = PiiRouting::default();
    if hits.is_empty() {
        return Ok(routing);
    }
    match policy {
        PiiPolicy::Disabled => {}
        PiiPolicy::Block => {
            return Err(GatewayError::Forbidden(format!(
                "blocked by gateway PII policy: {hits:?}"
            )));
        }
        PiiPolicy::PinToLocalOnly => routing.force_local = true,
        PiiPolicy::PinToLocalOrZdr => routing.force_zdr = true,
        // A policy this version does not know fails closed.
        _ => {
            return Err(GatewayError::Forbidden(format!(
                "blocked by gateway PII policy {policy:?}: {hits:?}"
            )));
        }
    }
    Ok(routing)
}

fn scan_texts<'a>(
    policy: PiiPolicy,
    texts: impl IntoIterator<Item = &'a str>,
) -> Result<PiiRouting, GatewayError> {
    if policy == PiiPolicy::Disabled {
        return Ok(PiiRouting::default());
    }
    let mut hits = Vec::new();
    for text in texts {
        PiiScanner::scan_text(text, &mut hits);
    }
    apply_pii_policy(policy, &hits)
}

/// Scans a chat request. With pass-through enabled the raw body may be forwarded as-is, so every
/// string in it is scanned too, not only the fields the dialect parser kept.
fn scan_chat(
    state: &GatewayState,
    req: &ChatRequest,
    raw: &Value,
) -> Result<PiiRouting, GatewayError> {
    if state.pii_policy == PiiPolicy::Disabled {
        return Ok(PiiRouting::default());
    }
    let hits = if state.enable_passthrough {
        PiiScanner::scan_json(raw)
    } else {
        PiiScanner::scan_request(req)
    };
    apply_pii_policy(state.pii_policy, &hits)
}

fn parse_json(body: &[u8], what: &str) -> Result<Value, GatewayError> {
    crate::wire::decode(body)
        .map_err(|e| GatewayError::BadRequest(format!("invalid {what} JSON: {e}")))
}

fn embedding_dimensions(val: &Value, field: &str) -> Result<Option<u32>, GatewayError> {
    val.get(field)
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    GatewayError::BadRequest(format!("`{field}` must be a positive 32-bit integer"))
                })
        })
        .transpose()
}

async fn post_embeddings(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let key = authenticate(&state, &headers)?;
    let body = read_body(&state, body).await?;
    let val = parse_json(&body, "embeddings")?;
    if val
        .get("encoding_format")
        .is_some_and(|format| format != "float")
    {
        return Err(GatewayError::BadRequest(
            "only float embedding encoding is supported".into(),
        ));
    }
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| GatewayError::BadRequest("embeddings request missing `model`".into()))?;
    let inputs: Vec<String> = match val.get("input") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|item| {
                item.as_str().map(str::to_string).ok_or_else(|| {
                    GatewayError::BadRequest(
                        "embeddings `input` array elements must be strings".into(),
                    )
                })
            })
            .collect::<Result<_, _>>()?,
        _ => {
            return Err(GatewayError::BadRequest(
                "embeddings request missing string or string-array `input`".into(),
            ));
        }
    };
    if inputs.is_empty() {
        return Err(GatewayError::BadRequest(
            "embeddings `input` must not be empty".into(),
        ));
    }
    let dimensions = embedding_dimensions(&val, "dimensions")?;
    let (resp, hit) = embed_call(
        &state,
        key,
        &headers,
        model,
        inputs,
        dimensions,
        "openai_embeddings",
    )
    .await?;
    let data: Vec<Value> = resp
        .embeddings
        .into_iter()
        .enumerate()
        .map(|(i, vec)| json!({ "object": "embedding", "index": i, "embedding": vec }))
        .collect();
    Ok(cached_response(
        hit,
        json!({
            "object": "list",
            "data": data,
            "model": resp.meta.resolved_model,
            "usage": {
                "prompt_tokens": resp.usage.input_tokens,
                "total_tokens": resp.usage.total_tokens(),
            }
        }),
    ))
}

fn cached_response(hit: bool, body: Value) -> Response {
    let mut response = Json(body).into_response();
    if hit {
        response
            .headers_mut()
            .insert("x-connectllm-cache", HeaderValue::from_static("hit"));
    }
    response
}

/// Shared embeddings path for `/v1/embeddings` and Gemini `embedContent`: policy, metering,
/// dispatch and settlement.
async fn embed_call(
    state: &Arc<GatewayState>,
    key: Option<VirtualKeyConfig>,
    headers: &HeaderMap,
    model: &str,
    inputs: Vec<String>,
    dimensions: Option<u32>,
    dialect_label: &'static str,
) -> Result<(connectllm_core::EmbeddingResponse, bool), GatewayError> {
    let req_id = next_request_id();
    let pii = scan_texts(state.pii_policy, inputs.iter().map(String::as_str))?;
    let route = resolve_route(
        state,
        key.as_ref(),
        headers,
        model,
        pii,
        Capability::Embeddings,
        &req_id,
    )?;
    #[cfg(feature = "response-cache")]
    let access = if state.responses.enabled(state) {
        let bytes = serde_json::to_vec(&(model, &inputs, dimensions, dialect_label)).ok();
        state
            .responses
            .access(
                state,
                &route,
                key.as_ref(),
                headers,
                "embed_call_vector",
                bytes.as_deref(),
            )
            .await
    } else {
        None
    };
    #[cfg(feature = "response-cache")]
    let cached = access
        .as_ref()
        .and_then(cache::Access::body)
        .and_then(|b| serde_json::from_slice::<connectllm_core::EmbeddingResponse>(&b).ok());
    #[cfg(feature = "response-cache")]
    let hit = cached.is_some();
    #[cfg(not(feature = "response-cache"))]
    let hit = false;
    let mut meter = Meter::begin(
        state,
        key,
        req_id,
        route.trace.clone(),
        MeterPlan {
            operation: "embeddings",
            dialect_label,
            request_model: route.effective_model.clone(),
            endpoint_hint: route.endpoint_hint.clone(),
            input_estimate: estimate_text_tokens(inputs.iter().map(String::as_str)),
            max_output_tokens: 0,
            all_free: route.all_free,
            free: hit,
            passthrough: false,
            stream: false,
            mode: RequestedMode::default(),
        },
    )
    .await?;
    let mut embed_req = EmbeddingRequest::new(route.effective_model.clone(), inputs);
    embed_req.dimensions = dimensions;
    #[cfg(feature = "response-cache")]
    if let (Some(access), Some(cached)) = (&access, cached) {
        access.settle_hit(state, meter, route.endpoint_hint).await?;
        return Ok((cached, true));
    }
    meter.dispatched().await?;
    match until_shutdown(state, state.client.embed(&route.ctx, embed_req)).await {
        Ok(resp) => {
            meter
                .settle(Outcome {
                    endpoint: resp.meta.resolved_endpoint.clone(),
                    response_model: Some(resp.meta.resolved_model.clone()),
                    usage: {
                        let mut usage = resp.usage.clone();
                        usage.output_tokens = 0;
                        usage
                    },
                    cost: resp.usage.cost_microdollars,
                    status: 200,
                    ..Default::default()
                })
                .await?;
            #[cfg(feature = "response-cache")]
            if let Some(access) = access
                && let Ok(body) = serde_json::to_vec(&resp)
            {
                access.store(state, &route, body.into(), &resp.usage).await;
            }
            Ok((resp, false))
        }
        Err(err) => Err(settle_failure(state, meter, &route.endpoint_hint, err).await),
    }
}

/// Records a call that failed upstream (no usage billed) and returns the error for the client.
/// Ledger failures are logged; the client already gets an error. A call cancelled because the
/// gateway is shutting down is reported as [`GatewayError::ShuttingDown`].
async fn settle_failure(
    state: &GatewayState,
    meter: Meter,
    endpoint: &str,
    err: connectllm_core::LlmError,
) -> GatewayError {
    let gateway_err =
        if matches!(err, connectllm_core::LlmError::Cancelled) && state.shutdown.is_cancelled() {
            GatewayError::ShuttingDown
        } else {
            GatewayError::Upstream(err.clone())
        };
    let err = &err;
    let status = gateway_err.status().as_u16();
    let req_id = meter.req_id().to_string();
    let provenance = err.provenance();
    let mut usage = provenance.and_then(|p| p.usage.clone()).unwrap_or_default();
    let status_code = provenance.and_then(|p| p.http_status);
    let billable = status_code.is_some_and(|s| (200..300).contains(&s))
        || (status_code.is_none()
            && matches!(
                err,
                connectllm_core::LlmError::Transient { .. } | connectllm_core::LlmError::Cancelled
            ));
    if billable {
        usage.estimate_missing(meter.input_estimate(), 0);
    }
    if let Err(ledger_err) = meter
        .settle(Outcome {
            endpoint: provenance
                .and_then(|p| p.endpoint.clone())
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| endpoint.to_string()),
            response_model: None,
            cost: if billable {
                usage.cost_microdollars
            } else {
                Some(0)
            },
            usage,
            status,
            error_type: Some(gateway_err.code().into()),
            ..Default::default()
        })
        .await
    {
        tracing::error!(request_id = %req_id, error = %ledger_err, "failed recording upstream failure");
    }
    gateway_err
}

/// Runs an upstream call, ending it with [`LlmError::Cancelled`](connectllm_core::LlmError) as
/// soon as the gateway cancels in-flight work at shutdown.
async fn until_shutdown<T>(
    state: &GatewayState,
    call: impl Future<Output = Result<T, connectllm_core::LlmError>>,
) -> Result<T, connectllm_core::LlmError> {
    tokio::select! {
        biased;
        () = state.shutdown.cancelled() => Err(connectllm_core::LlmError::Cancelled),
        result = call => result,
    }
}

async fn post_rerank(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let key = authenticate(&state, &headers)?;
    let body = read_body(&state, body).await?;
    let val = parse_json(&body, "rerank")?;
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| GatewayError::BadRequest("rerank request missing `model`".into()))?;
    let query = val
        .get("query")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            GatewayError::BadRequest("rerank request missing non-empty `query`".into())
        })?;
    let doc_arr = val
        .get("documents")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            GatewayError::BadRequest("rerank request missing `documents` array".into())
        })?;
    let documents = doc_arr
        .iter()
        .map(|item| {
            item.as_str()
                .or_else(|| item.get("text").and_then(Value::as_str))
                .map(str::to_string)
                .ok_or_else(|| {
                    GatewayError::BadRequest(
                        "rerank `documents` elements must be strings or `{ \"text\": ... }` objects"
                            .into(),
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if documents.is_empty() {
        return Err(GatewayError::BadRequest(
            "rerank `documents` must not be empty".into(),
        ));
    }

    let req_id = next_request_id();
    let texts = || std::iter::once(query).chain(documents.iter().map(String::as_str));
    let pii = scan_texts(state.pii_policy, texts())?;
    let route = resolve_route(
        &state,
        key.as_ref(),
        &headers,
        model,
        pii,
        Capability::Rerank,
        &req_id,
    )?;
    #[cfg(feature = "response-cache")]
    let access = if state.responses.enabled(&state) {
        let bytes = serde_json::to_vec(&(model, query, &documents, val.get("top_n"))).ok();
        state
            .responses
            .access(
                &state,
                &route,
                key.as_ref(),
                &headers,
                "post_rerank_vector",
                bytes.as_deref(),
            )
            .await
    } else {
        None
    };
    #[cfg(feature = "response-cache")]
    let cached = access
        .as_ref()
        .and_then(cache::Access::body)
        .and_then(|b| serde_json::from_slice::<connectllm_core::RerankResponse>(&b).ok());
    #[cfg(feature = "response-cache")]
    let hit = cached.is_some();
    #[cfg(not(feature = "response-cache"))]
    let hit = false;
    let mut meter = Meter::begin(
        &state,
        key,
        req_id.clone(),
        route.trace.clone(),
        MeterPlan {
            operation: "rerank",
            dialect_label: "rerank",
            request_model: route.effective_model.clone(),
            endpoint_hint: route.endpoint_hint.clone(),
            input_estimate: estimate_text_tokens(texts()),
            max_output_tokens: 0,
            all_free: route.all_free,
            free: hit,
            passthrough: false,
            stream: false,
            mode: RequestedMode::default(),
        },
    )
    .await?;
    let mut rerank_req =
        RerankRequest::new(route.effective_model.clone(), query.to_string(), documents);
    rerank_req.top_n = val.get("top_n").and_then(Value::as_u64).map(|n| n as usize);
    #[cfg(feature = "response-cache")]
    if let (Some(access), Some(cached)) = (&access, cached) {
        access
            .settle_hit(&state, meter, route.endpoint_hint)
            .await?;
        return Ok(render_rerank(req_id, cached, true));
    }
    meter.dispatched().await?;
    let resp = match until_shutdown(&state, state.client.rerank(&route.ctx, rerank_req)).await {
        Ok(resp) => resp,
        Err(err) => {
            return Err(settle_failure(&state, meter, &route.endpoint_hint, err).await);
        }
    };
    meter
        .settle(Outcome {
            endpoint: resp.meta.resolved_endpoint.clone(),
            response_model: Some(resp.meta.resolved_model.clone()),
            usage: {
                let mut usage = resp.usage.clone();
                usage.output_tokens = 0;
                usage
            },
            cost: resp.usage.cost_microdollars,
            status: 200,
            ..Default::default()
        })
        .await?;
    #[cfg(feature = "response-cache")]
    if let Some(access) = access
        && let Ok(body) = serde_json::to_vec(&resp)
    {
        access.store(&state, &route, body.into(), &resp.usage).await;
    }
    Ok(render_rerank(req_id, resp, false))
}

fn render_rerank(req_id: String, resp: connectllm_core::RerankResponse, hit: bool) -> Response {
    let results: Vec<Value> = resp
        .results
        .into_iter()
        .map(|r| json!({ "index": r.index, "relevance_score": r.relevance_score }))
        .collect();
    cached_response(
        hit,
        json!({
            "id": req_id,
            "results": results,
            "usage": {
                "input_tokens": resp.usage.input_tokens,
                "total_tokens": resp.usage.total_tokens(),
            },
            "meta": {
                "endpoint_id": resp.meta.resolved_endpoint,
                "model": resp.meta.resolved_model,
                "latency_ms": resp.meta.total_latency_ms,
            }
        }),
    )
}

async fn post_open_responses(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    chat_ingress(state, IngressDialect::OpenResponses, headers, body).await
}

async fn post_openai_chat(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    chat_ingress(state, IngressDialect::OpenAiChat, headers, body).await
}

async fn post_anthropic_messages(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    chat_ingress(state, IngressDialect::AnthropicMessages, headers, body).await
}

/// Token counting: authenticated, rate-limited and audited like other calls, never billed.
async fn token_count(
    state: &Arc<GatewayState>,
    key: Option<VirtualKeyConfig>,
    headers: &HeaderMap,
    mut chat_req: ChatRequest,
    dialect_label: &'static str,
) -> Result<TokenCountResponse, GatewayError> {
    let req_id = next_request_id();
    let pii = if state.pii_policy == PiiPolicy::Disabled {
        PiiRouting::default()
    } else {
        apply_pii_policy(state.pii_policy, &PiiScanner::scan_request(&chat_req))?
    };
    let route = resolve_route(
        state,
        key.as_ref(),
        headers,
        &chat_req.model,
        pii,
        Capability::TokenCount,
        &req_id,
    )?;
    let mut meter = Meter::begin(
        state,
        key,
        req_id,
        route.trace.clone(),
        MeterPlan {
            operation: "count_tokens",
            dialect_label,
            request_model: route.effective_model.clone(),
            endpoint_hint: route.endpoint_hint.clone(),
            input_estimate: 0,
            max_output_tokens: 0,
            all_free: route.all_free,
            free: true,
            passthrough: false,
            stream: false,
            mode: RequestedMode::default(),
        },
    )
    .await?;
    chat_req.model = route.effective_model;
    meter.dispatched().await?;
    match until_shutdown(
        state,
        state
            .client
            .count_tokens(&route.ctx, TokenCountRequest::from_chat(chat_req)),
    )
    .await
    {
        Ok(resp) => {
            meter
                .settle(Outcome {
                    endpoint: route.endpoint_hint,
                    response_model: None,
                    usage: Usage::default(),
                    cost: Some(0),
                    status: 200,
                    ..Default::default()
                })
                .await?;
            Ok(resp)
        }
        Err(err) => Err(settle_failure(state, meter, &route.endpoint_hint, err).await),
    }
}

async fn post_anthropic_count_tokens(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let key = authenticate(&state, &headers)?;
    let body = read_body(&state, body).await?;
    let raw = parse_json(&body, "messages")?;
    let parsed = anthropic_messages_value(&raw).map_err(GatewayError::BadRequest)?;
    let resp = token_count(
        &state,
        key,
        &headers,
        parsed.request,
        "anthropic_count_tokens",
    )
    .await?;
    Ok(Json(json!({ "input_tokens": resp.input_tokens })).into_response())
}

async fn post_open_responses_input_tokens(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let key = authenticate(&state, &headers)?;
    let body = read_body(&state, body).await?;
    let raw = parse_json(&body, "responses")?;
    let parsed = open_responses_value(&raw).map_err(GatewayError::BadRequest)?;
    let resp = token_count(
        &state,
        key,
        &headers,
        parsed.request,
        "open_responses_input_tokens",
    )
    .await?;
    Ok(Json(json!({
        "object": "response.input_tokens",
        "input_tokens": resp.input_tokens,
    }))
    .into_response())
}

/// The Gemini actions the gateway serves on `/v1beta/models/{model}:{action}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeminiAction {
    GenerateContent,
    StreamGenerateContent,
    CountTokens,
    EmbedContent,
}

impl GeminiAction {
    fn parse(action: &str) -> Option<Self> {
        match action {
            "generateContent" => Some(Self::GenerateContent),
            "streamGenerateContent" => Some(Self::StreamGenerateContent),
            "countTokens" => Some(Self::CountTokens),
            "embedContent" => Some(Self::EmbedContent),
            _ => None,
        }
    }
}

/// Splits and validates the decoded `{model}:{action}` path segment. The model may itself
/// contain `:` (Ollama tags), so the action is the text after the last `:`.
fn parse_gemini_target(model_action: &str) -> Result<(String, GeminiAction), GatewayError> {
    let (model, action) = model_action.rsplit_once(':').ok_or_else(|| {
        GatewayError::NotFound("Gemini route must be `/v1beta/models/{model}:{action}`".into())
    })?;
    let action = GeminiAction::parse(action).ok_or_else(|| {
        GatewayError::NotFound(format!(
            "unsupported Gemini action `{action}`; supported: generateContent, streamGenerateContent, countTokens, embedContent"
        ))
    })?;
    let bad_char = model
        .chars()
        .any(|c| matches!(c, '?' | '#' | '/' | '%' | '\\') || c.is_control());
    if model.is_empty() || model == "." || model == ".." || bad_char {
        return Err(GatewayError::BadRequest(format!(
            "invalid Gemini model name `{}`",
            model.escape_default()
        )));
    }
    Ok((model.to_string(), action))
}

/// Upstream path for a Gemini pass-through call, built from validated parts only.
fn gemini_upstream_path(model: &str, stream: bool) -> String {
    use percent_encoding::{AsciiSet, CONTROLS, utf8_percent_encode};
    const SEGMENT: &AsciiSet = &CONTROLS
        .add(b' ')
        .add(b'"')
        .add(b'#')
        .add(b'%')
        .add(b'/')
        .add(b'<')
        .add(b'>')
        .add(b'?')
        .add(b'\\')
        .add(b'^')
        .add(b'`')
        .add(b'{')
        .add(b'|')
        .add(b'}');
    let model = utf8_percent_encode(model, SEGMENT);
    if stream {
        format!("/models/{model}:streamGenerateContent?alt=sse")
    } else {
        format!("/models/{model}:generateContent")
    }
}

async fn post_gemini(
    State(state): State<Arc<GatewayState>>,
    Path(model_action): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let key = authenticate(&state, &headers)?;
    let (model, action) = parse_gemini_target(&model_action)?;
    let body = read_body(&state, body).await?;
    match action {
        GeminiAction::CountTokens => {
            let val = parse_json(&body, "Gemini countTokens")?;
            let inner = val.get("generateContentRequest").unwrap_or(&val);
            let parsed =
                gemini_generate_value(&model, false, inner).map_err(GatewayError::BadRequest)?;
            let resp =
                token_count(&state, key, &headers, parsed.request, "gemini_count_tokens").await?;
            Ok(Json(json!({ "totalTokens": resp.input_tokens })).into_response())
        }
        GeminiAction::EmbedContent => {
            let val = parse_json(&body, "Gemini embedContent")?;
            let texts: Vec<String> = val
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
                .map(|parts| {
                    parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(Value::as_str).map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if texts.len() != 1
                || val["content"]["parts"]
                    .as_array()
                    .is_none_or(|p| p.len() != 1)
                || val.get("taskType").is_some()
            {
                return Err(GatewayError::BadRequest(
                    "embedContent translation supports one text part and no taskType".into(),
                ));
            }
            if texts.is_empty() {
                return Err(GatewayError::BadRequest(
                    "Gemini embedContent request missing `content.parts[].text`".into(),
                ));
            }
            let dimensions = embedding_dimensions(&val, "outputDimensionality")?;
            let (resp, hit) = embed_call(
                &state,
                key,
                &headers,
                &model,
                texts,
                dimensions,
                "gemini_embed_content",
            )
            .await?;
            let values = resp.embeddings.into_iter().next().unwrap_or_default();
            Ok(cached_response(
                hit,
                json!({ "embedding": { "values": values } }),
            ))
        }
        GeminiAction::GenerateContent | GeminiAction::StreamGenerateContent => {
            let stream = action == GeminiAction::StreamGenerateContent;
            let raw = parse_json(&body, "Gemini generateContent")?;
            let parsed =
                gemini_generate_value(&model, stream, &raw).map_err(GatewayError::BadRequest)?;
            let upstream_path = gemini_upstream_path(&model, stream);
            dispatch_chat(state, key, parsed, headers, raw, body, &upstream_path).await
        }
    }
}

async fn chat_ingress(
    state: Arc<GatewayState>,
    dialect: IngressDialect,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let key = authenticate(&state, &headers)?;
    let body = read_body(&state, body).await?;
    let raw = parse_json(&body, dialect.as_str())?;
    let parsed = match dialect {
        IngressDialect::OpenResponses => open_responses_value(&raw),
        IngressDialect::OpenAiChat => openai_chat_value(&raw),
        IngressDialect::AnthropicMessages => anthropic_messages_value(&raw),
        IngressDialect::GeminiGenerate => {
            return Err(GatewayError::NotFound(
                "Gemini requests use /v1beta/models/{model}:{action}".into(),
            ));
        }
    }
    .map_err(GatewayError::BadRequest)?;
    let upstream_path = match dialect {
        IngressDialect::OpenResponses => "/responses",
        IngressDialect::OpenAiChat => "/chat/completions",
        _ => "/v1/messages",
    };
    dispatch_chat(state, key, parsed, headers, raw, body, upstream_path).await
}

fn chat_operation(dialect: IngressDialect) -> &'static str {
    match dialect {
        IngressDialect::GeminiGenerate => "generate_content",
        _ => "chat",
    }
}

async fn dispatch_chat(
    state: Arc<GatewayState>,
    key: Option<VirtualKeyConfig>,
    parsed: ParsedIngressRequest,
    headers: HeaderMap,
    raw: Value,
    raw_body: Bytes,
    upstream_path: &str,
) -> Result<Response, GatewayError> {
    let req_id = next_request_id();
    let mut req = parsed.request;
    let dialect = parsed.dialect;

    let pii = scan_chat(&state, &req, &raw)?;
    let route = resolve_route(
        &state,
        key.as_ref(),
        &headers,
        &req.model,
        pii,
        Capability::Chat,
        &req_id,
    )?;
    let mut route = route;
    if let connectllm_core::RoutingPolicy::Smart { fallback_chain, .. } = &route.ctx.routing {
        let mut checked = state
            .client
            .filter_discovered_models(&route.ctx, fallback_chain)
            .await;
        checked.retain(|(id, model)| {
            state.client.endpoints()[id]
                .check_declared_chat(model, &req, parsed.stream)
                .is_ok()
        });
        let Some((id, _)) = checked.first() else {
            return Err(GatewayError::BadRequest(
                "no eligible endpoint serves this model".into(),
            ));
        };
        route.endpoint_hint = id.clone();
        route.all_free = checked
            .iter()
            .all(|(id, _)| !state.client.endpoints()[id].billable());
        route.ctx = route.ctx.with_fallback_chain(checked);
    } else {
        state.client.endpoints()[&route.endpoint_hint]
            .check_declared_chat(&route.effective_model, &req, parsed.stream)
            .map_err(|e| GatewayError::BadRequest(e.to_string()))?;
    }
    drop_unroutable_reasoning(&state, &route.ctx, dialect, &mut req);
    // A body holding an envelope is translated, so the envelope is unwrapped before the
    // provider sees it.
    let passthrough_ep = if state.enable_passthrough
        && route.effective_model == req.model
        && !envelope::mentions_envelope(&raw_body)
    {
        select_passthrough_endpoint(&state, &route.ctx, dialect).map(str::to_string)
    } else {
        None
    };
    if passthrough_ep.is_none() {
        // A translated request carries the client's betas to an upstream that has them, so
        // fields such as `context_management` keep the beta that enables them.
        let betas = client_betas(&headers, &state.anthropic_beta_allowlist)?;
        // The actual target can change during ranking or failover. Its adapter
        // decides whether the beta can be represented under the degradation policy.
        req.provider_betas = betas;
    }
    if state.require_native_chat && passthrough_ep.is_none() {
        return Err(GatewayError::BadRequest(
            "native chat required, no matching pass-through target".into(),
        ));
    }
    if let (None, Some(reason)) = (&passthrough_ep, parsed.native_only) {
        return Err(GatewayError::BadRequest(reason));
    }
    if dialect == IngressDialect::OpenResponses
        && raw.get("background") == Some(&Value::Bool(true))
        && let Some(ep_id) = &passthrough_ep
    {
        // The provider keeps a background response's data while it runs, so it cannot serve a
        // route that asks for zero retention or an endpoint declared zero-retention.
        if route.require_zdr || state.client.endpoints().get(ep_id).is_some_and(|ep| ep.zdr) {
            return Err(GatewayError::Forbidden(format!(
                "`background` responses are kept by the provider while they run, so they cannot be sent to endpoint `{ep_id}` under a zero-data-retention requirement"
            )));
        }
        route.background = Some(BackgroundSubmit {
            owner: key.as_ref().map(|k| k.id.clone()),
        });
    }
    let multiple = ["/n", "/best_of", "/generationConfig/candidateCount"]
        .iter()
        .any(|p| raw.pointer(p).is_some_and(|v| v.as_u64() != Some(1)));
    if multiple
        && (passthrough_ep.is_none()
            || key
                .as_ref()
                .is_some_and(|k| k.max_budget_microdollars.is_some() || k.tpm_limit.is_some()))
    {
        return Err(GatewayError::BadRequest(
            "multiple choices require unmetered native pass-through".into(),
        ));
    }
    #[cfg(feature = "response-cache")]
    let cached = {
        let eligible = !parsed.stream
            && dialect == IngressDialect::OpenAiChat
            && req.provider_betas.is_empty()
            && cache::plain_chat(&raw);
        let operation = if passthrough_ep.is_some() {
            "native"
        } else {
            "translated"
        };
        route.cache_access = state
            .responses
            .access(
                &state,
                &route,
                key.as_ref(),
                &headers,
                operation,
                eligible.then_some(raw_body.as_ref()),
            )
            .await;
        route
            .cache_access
            .as_ref()
            .and_then(cache::Access::body)
            .is_some()
    };
    #[cfg(not(feature = "response-cache"))]
    let cached = false;
    let meter = Meter::begin(
        &state,
        key,
        req_id,
        route.trace.clone(),
        MeterPlan {
            operation: chat_operation(dialect),
            dialect_label: dialect.as_str(),
            request_model: route.effective_model.clone(),
            endpoint_hint: route.endpoint_hint.clone(),
            input_estimate: estimate_chat_input_tokens(&req),
            max_output_tokens: max_output_tokens(
                &state,
                &route.effective_model,
                req.max_output_tokens,
            ),
            all_free: route.all_free,
            free: cached,
            passthrough: passthrough_ep.is_some(),
            stream: parsed.stream,
            mode: RequestedMode::of(&req),
        },
    )
    .await?;

    #[cfg(feature = "response-cache")]
    if let Some(access) = route.cache_access.as_ref()
        && let Some(body) = access.body()
    {
        access
            .settle_hit(&state, meter, route.endpoint_hint)
            .await?;
        return Ok((
            [
                (http::header::CONTENT_TYPE, "application/json"),
                (http::HeaderName::from_static("x-connectllm-cache"), "hit"),
            ],
            body,
        )
            .into_response());
    }
    if let Some(pt_ep) = passthrough_ep {
        let forces_usage = parsed.stream && dialect == IngressDialect::OpenAiChat;
        // Usage chunks the client did not ask for are metered, then dropped from the relay.
        let strip_usage_chunk = forces_usage
            && raw.pointer("/stream_options/include_usage") != Some(&Value::Bool(true));
        let body = if forces_usage {
            with_include_usage(raw)?
        } else {
            raw_body
        };
        // `traceparent` travels on `route.ctx`, so the transport adds it.
        let fwd_headers = filter_passthrough_headers(&headers, &state.anthropic_beta_allowlist)?;
        let raw_req = RawHttpRequest {
            method: http::Method::POST,
            relative_path: upstream_path.to_string(),
            headers: fwd_headers,
            body: Some(body),
        };
        return if parsed.stream {
            passthrough_stream(
                state,
                meter,
                route,
                pt_ep,
                dialect,
                raw_req,
                strip_usage_chunk,
            )
            .await
        } else {
            passthrough_unary(state, meter, route, pt_ep, dialect, raw_req).await
        };
    }

    if parsed.stream {
        engine_stream(state, meter, route, dialect, req).await
    } else {
        engine_unary(state, meter, route, dialect, req).await
    }
}

/// Forces `stream_options.include_usage = true` so the upstream reports usage in a final chunk
/// (with empty `choices`). Forced even when the client set `false`: otherwise turning it off
/// would be a way to avoid billing. When the client did not ask for usage, the relay meters that
/// chunk and drops it, so clients that index `choices[0]` never see an empty `choices`.
fn with_include_usage(mut raw: Value) -> Result<Bytes, GatewayError> {
    if let Some(obj) = raw.as_object_mut() {
        let opts = obj.entry("stream_options").or_insert_with(|| json!({}));
        if !opts.is_object() {
            *opts = json!({});
        }
        if let Some(opts) = opts.as_object_mut() {
            opts.insert("include_usage".into(), Value::Bool(true));
        }
    }
    serde_json::to_vec(&raw)
        .map(Bytes::from)
        .map_err(|e| GatewayError::BadRequest(format!("failed re-encoding request: {e}")))
}

async fn passthrough_unary(
    state: Arc<GatewayState>,
    mut meter: Meter,
    #[allow(unused_mut)] mut route: Route,
    pt_ep: String,
    dialect: IngressDialect,
    raw_req: RawHttpRequest,
) -> Result<Response, GatewayError> {
    meter.dispatched().await?;
    let raw_resp =
        match until_shutdown(&state, state.client.send_raw(&route.ctx, &pt_ep, raw_req)).await {
            Ok(resp) => resp,
            Err(err) => {
                return Err(settle_failure(&state, meter, &pt_ep, err).await);
            }
        };
    let success = (200..300).contains(&raw_resp.status);
    let parsed = serde_json::from_slice::<Value>(&raw_resp.body);
    if success && parsed.is_err() {
        // The upstream did the work but sent something we cannot read: bill the estimate and
        // report a protocol error instead of billing nothing.
        let usage = settled_usage(
            &Usage::default(),
            false,
            false,
            meter.input_estimate(),
            raw_resp.body.len() as u64,
        );
        meter
            .settle(Outcome {
                endpoint: pt_ep.clone(),
                response_model: None,
                usage,
                cost: None,
                status: 502,
                error_type: Some("upstream_protocol_error".into()),
                ..Default::default()
            })
            .await?;
        return Err(GatewayError::UpstreamProtocol(format!(
            "endpoint `{pt_ep}` returned a success status with a body that is not JSON"
        )));
    }
    let value = parsed.ok();
    let reported = value
        .as_ref()
        .and_then(|v| parse_usage(dialect.wire_protocol(), v));
    let usage = settled_usage(
        reported.as_ref().unwrap_or(&Usage::default()),
        reported.is_some(),
        !success,
        meter.input_estimate(),
        if success
            && reported
                .as_ref()
                .is_none_or(|u| u.missing() || u.missing_output)
        {
            value
                .as_ref()
                .map_or(0, |v| crate::metering::unary_generated_bytes(dialect, v))
        } else {
            0
        },
    );
    let mut response_id = None;
    let mut finish_reasons = Vec::new();
    if let Some(v) = &value {
        crate::metering::observe_response_identity(
            dialect,
            v,
            &mut response_id,
            &mut finish_reasons,
        );
    }
    // A background submission is remembered in the transaction that bills it.
    let remember = match (&route.background, success, &value) {
        (Some(submit), true, Some(v)) => v.get("id").and_then(Value::as_str).map(|id| {
            let stopped = v
                .get("status")
                .and_then(Value::as_str)
                .is_some_and(background::is_stopped)
                && v.get("usage").is_some_and(Value::is_object);
            BackgroundWrite::Remember(background::record(
                submit,
                id,
                &pt_ep,
                &route.effective_model,
                stopped,
            ))
        }),
        _ => None,
    };
    meter
        .settle(Outcome {
            endpoint: pt_ep,
            response_model: value.as_ref().and_then(|v| response_model_of(dialect, v)),
            usage: usage.clone(),
            cost: None,
            status: raw_resp.status,
            response_id,
            finish_reasons,
            background: remember,
            ..Default::default()
        })
        .await?;

    #[cfg(feature = "response-cache")]
    if raw_resp.status == 200
        && value.as_ref().is_some_and(cache::plain_response)
        && !raw_resp.headers.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("cache-control") || name.eq_ignore_ascii_case("vary")
        })
        && let Some(access) = route.cache_access.take()
    {
        access
            .store(&state, &route, raw_resp.body.clone(), &usage)
            .await;
    }
    let status = StatusCode::from_u16(raw_resp.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp = Response::new(Body::from(raw_resp.body));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    relay_upstream_headers(&raw_resp.headers, !success, resp.headers_mut());
    resp.headers_mut()
        .insert("x-connectllm-passthrough", HeaderValue::from_static("true"));
    Ok(resp)
}

/// Copies the upstream response headers a client of a pass-through needs onto `out`: the
/// retry hint, the rate-limit state and the request id, and for an error also its content
/// type. Everything else (length, encoding, cookies, hop-by-hop headers) is the gateway's own.
fn relay_upstream_headers(upstream: &[(String, String)], error: bool, out: &mut HeaderMap) {
    for (name, value) in upstream {
        let lower = name.to_ascii_lowercase();
        let relay = matches!(
            lower.as_str(),
            "retry-after"
                | "retry-after-ms"
                | "request-id"
                | "x-request-id"
                | "x-goog-request-id"
                | "x-amzn-requestid"
                | "openai-organization"
        ) || lower.starts_with("x-ratelimit-")
            || lower.starts_with("anthropic-ratelimit-")
            || (error && lower == "content-type");
        if !relay {
            continue;
        }
        if let (Ok(name), Ok(value)) = (
            http::header::HeaderName::from_bytes(lower.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            out.insert(name, value);
        }
    }
}

/// Observe completion separately from the HTTP status already sent to the client.
/// What one native SSE event means for the relay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeFrame {
    /// An ordinary event.
    Data,
    UsageOnly,
    /// The event that ends a successful stream.
    Terminal,
    /// The upstream's own error event, which ends the stream in the client's API already.
    Error,
    /// Data that is not JSON.
    Malformed,
}

fn observe_native_frame(
    dialect: IngressDialect,
    meter: &mut StreamMeter,
    tail: &mut NativeStreamTail,
    data: &str,
) -> NativeFrame {
    let data = data.trim();
    if data.is_empty() {
        return NativeFrame::Data;
    }
    if dialect == IngressDialect::OpenAiChat && data == "[DONE]" {
        return NativeFrame::Terminal;
    }
    let Ok(val) = serde_json::from_str::<Value>(data) else {
        return NativeFrame::Malformed;
    };
    observe_sse_event(dialect, meter, &val);
    tail.observe(&val);
    if val.get("error").is_some_and(|e| !e.is_null())
        || matches!(val["type"].as_str(), Some("error" | "response.failed"))
    {
        return NativeFrame::Error;
    }
    if dialect == IngressDialect::OpenAiChat
        && val["choices"].as_array().is_some_and(Vec::is_empty)
        && val["usage"].is_object()
    {
        return NativeFrame::UsageOnly;
    }
    let terminal = match dialect {
        IngressDialect::OpenAiChat => val["choices"][0]["finish_reason"].is_string(),
        IngressDialect::OpenResponses => matches!(
            val["type"].as_str(),
            Some("response.completed" | "response.incomplete")
        ),
        IngressDialect::AnthropicMessages => val["type"] == "message_stop",
        IngressDialect::GeminiGenerate => val["candidates"][0]["finishReason"].is_string(),
    };
    if terminal {
        NativeFrame::Terminal
    } else {
        NativeFrame::Data
    }
}

/// `frames` as one chunk of the relayed body.
fn joined(frames: Vec<String>) -> Bytes {
    Bytes::from(frames.concat())
}

/// One parsed SSE event written back out.
fn encode_sse_frame(frame: &connectllm_engine::protocols::SseFrame) -> String {
    let mut out = String::with_capacity(frame.data.len() + 16);
    if let Some(event) = &frame.event {
        out.push_str("event: ");
        out.push_str(event);
        out.push('\n');
    }
    for line in frame.data.split('\n') {
        out.push_str("data: ");
        out.push_str(line);
        out.push('\n');
    }
    out.push('\n');
    out
}

async fn passthrough_stream(
    state: Arc<GatewayState>,
    mut meter: Meter,
    route: Route,
    pt_ep: String,
    dialect: IngressDialect,
    raw_req: RawHttpRequest,
    strip_usage_chunk: bool,
) -> Result<Response, GatewayError> {
    meter.dispatched().await?;
    let raw_resp = match until_shutdown(
        &state,
        state.client.send_raw_stream(&route.ctx, &pt_ep, raw_req),
    )
    .await
    {
        Ok(resp) => resp,
        Err(err) => {
            return Err(settle_failure(&state, meter, &pt_ep, err).await);
        }
    };
    let status = StatusCode::from_u16(raw_resp.status).unwrap_or(StatusCode::OK);
    let cancel_token = route.ctx.cancel.clone();
    let shutdown = state.shutdown.clone();
    let upstream_headers = raw_resp.headers;
    let mut upstream = raw_resp.stream;
    let first = tokio::select! {
        biased;
        () = shutdown.cancelled() => None,
        chunk = upstream.next() => Some(chunk),
    };
    let background = route
        .background
        .clone()
        .map(|submit| (submit, route.effective_model.clone()));
    let stream_request = meter.req_id().to_string();
    let mut stream_meter = StreamMeter::new(meter, pt_ep, raw_resp.status);
    // Only a successful stream is SSE; an error status relays the upstream's error body as is.
    let sse = (200..300).contains(&raw_resp.status);

    let sse_stream = async_stream::stream! {
        let _cancel_guard = CancelOnDrop(cancel_token);
        let mut sniffer = SseParser::default();
        let mut tail = NativeStreamTail::new(dialect);
        let mut first = first;
        let mut complete = false;
        let mut failed = false;
        // The client has seen an event that ends the stream: the upstream's error or ours.
        let mut ended = false;
        // A background submission, until the stream has shown the response id to remember it by.
        let mut background = background.filter(|_| sse);
        let mut remembered: Option<String> = None;
        loop {
            let next = match first.take() {
                Some(chunk) => Ok(chunk),
                None => next_or_stop(&shutdown, state.limits.request_timeout, upstream.next()).await,
            };
            let chunk_res = match next {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(StreamStop::Idle) => {
                    stream_meter.status = 504;
                    stream_meter.error_type = Some("upstream_idle_timeout".into());
                    failed = true;
                    if sse && !ended {
                        ended = true;
                        let err = GatewayError::Timeout(state.limits.request_timeout);
                        yield Ok::<Bytes, std::io::Error>(joined(tail.render_error(&err)));
                    }
                    break;
                }
                Err(StreamStop::Shutdown) => {
                    stream_meter.stopped_for_shutdown();
                    failed = true;
                    if sse && !ended {
                        ended = true;
                        yield Ok::<Bytes, std::io::Error>(joined(tail.render_error(&GatewayError::ShuttingDown)));
                    }
                    break;
                }
            };
            match chunk_res {
                Ok(bytes) => {
                    if !sse {
                        yield Ok::<Bytes, std::io::Error>(bytes);
                        continue;
                    }
                    let mut relayed = String::new();
                    let mut reframe = strip_usage_chunk;
                    match sniffer.push_bytes(&bytes) {
                        Err(_) => {
                            failed = true;
                            reframe = false;
                        }
                        Ok(frames) => for frame in frames {
                            match observe_native_frame(dialect, &mut stream_meter, &mut tail, &frame.data) {
                                NativeFrame::UsageOnly if reframe => continue,
                                NativeFrame::Data | NativeFrame::UsageOnly => {}
                                NativeFrame::Terminal => complete = true,
                                NativeFrame::Error => {
                                    failed = true;
                                    ended = true;
                                }
                                NativeFrame::Malformed => failed = true,
                            }
                            if reframe {
                                relayed.push_str(&encode_sse_frame(&frame));
                            }
                        }
                    }
                    if let (Some((submit, model)), Some(id)) = (&background, &stream_meter.response_id) {
                        // Remembered before the client sees the id, so it can follow up at once.
                        let mut record = background::record(submit, id, &stream_meter.endpoint, model, false);
                        // Links the stream's pending hold to the response, for reconciliation.
                        record.stream_request = Some(stream_request.clone());
                        if let Err(err) = state.ledger.remember_background(record).await {
                            tracing::error!(error = %err, "failed remembering a background response");
                        }
                        // From here the stream's event, even if the client leaves, bills only
                        // what a follow-up has not billed already.
                        stream_meter.background = Some(BackgroundWrite::Stream { id: id.clone(), r#final: false });
                        remembered = Some(id.clone());
                        background = None;
                    }
                    // A Responses terminal event can be the last poll by the consumer.
                    if dialect == IngressDialect::OpenResponses && complete && !failed {
                        if let Some(id) = remembered.take() && stream_meter.usage_final {
                            stream_meter.background = Some(BackgroundWrite::Stream { id, r#final: true });
                        }
                        if let Err(err) = stream_meter.settle(true).await {
                            tracing::error!(error = %err, "failed settling Responses stream");
                            yield Err(std::io::Error::other("stream settlement failed"));
                            return;
                        }
                        yield Ok::<Bytes,std::io::Error>(bytes);
                        return;
                    }
                    if !reframe {
                        yield Ok::<Bytes, std::io::Error>(bytes);
                    } else if !relayed.is_empty() {
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(relayed));
                    }
                }
                Err(err) => {
                    complete = false;
                    stream_meter.status = 502;
                    if sse && !ended {
                        ended = true;
                        yield Ok::<Bytes, std::io::Error>(joined(tail.render_error(&GatewayError::Upstream(err))));
                    }
                    break;
                }
            }
        }
        // An unterminated trailing event is discarded (WHATWG SSE rules).
        sniffer.finish();
        // An upstream that closed before its terminal event (or sent data that is not SSE)
        // gets the stream error a translated stream would end with.
        if sse && !complete && !ended {
            let err = GatewayError::UpstreamProtocol(
                "the upstream stream ended before its terminal event".into(),
            );
            yield Ok::<Bytes, std::io::Error>(joined(tail.render_error(&err)));
        }
        complete &= !failed;
        if let Some(id) = remembered
            && complete
            && stream_meter.usage_final
        {
            // The stream's own event carries the final usage, which settles the response.
            stream_meter.background = Some(BackgroundWrite::Stream { id, r#final: true });
        }
        stream_meter.finish(complete).await;
    };

    let mut resp = Response::new(Body::from_stream(sse_stream));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    relay_upstream_headers(&upstream_headers, !sse, resp.headers_mut());
    resp.headers_mut()
        .insert("x-connectllm-passthrough", HeaderValue::from_static("true"));
    Ok(resp)
}

async fn engine_stream(
    state: Arc<GatewayState>,
    mut meter: Meter,
    route: Route,
    dialect: IngressDialect,
    req: ChatRequest,
) -> Result<Response, GatewayError> {
    meter.dispatched().await?;
    let mut inner_stream =
        match until_shutdown(&state, state.client.chat_stream(&route.ctx, req)).await {
            Ok(s) => s,
            Err(err) => {
                return Err(settle_failure(&state, meter, &route.endpoint_hint, err).await);
            }
        };
    let cancel_token = route.ctx.cancel.clone();
    let shutdown = state.shutdown.clone();
    let first = tokio::select! {
        biased;
        () = shutdown.cancelled() => None,
        event = inner_stream.next() => Some(event),
    };
    let mut stream_meter = StreamMeter::new(meter, route.endpoint_hint, 200);
    let sse_stream = async_stream::stream! {
        let _cancel_guard = CancelOnDrop(cancel_token);
        let mut renderer = SseDialectRenderer::new(dialect);
        let mut complete = false;
        let mut first = first;
        loop {
            let next = match first.take() {
                Some(event) => Ok(event),
                None => next_or_stop(&shutdown, state.limits.request_timeout, inner_stream.next()).await,
            };
            let ev_res = match next {
                Ok(Some(event)) => event,
                Ok(None) => break,
                Err(StreamStop::Idle) => {
                    stream_meter.status = 504;
                    stream_meter.error_type = Some("upstream_idle_timeout".into());
                    for frame in renderer.render_error(&GatewayError::Timeout(state.limits.request_timeout)) {
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(frame));
                    }
                    break;
                }
                Err(StreamStop::Shutdown) => {
                    stream_meter.stopped_for_shutdown();
                    for frame in renderer.render_error(&GatewayError::ShuttingDown) {
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(frame));
                    }
                    break;
                }
            };
            match ev_res {
                Ok(ev) => {
                    stream_meter.generated_chars = stream_meter.generated_chars.saturating_add(ev.generated_bytes());
                    match &ev {
                        StreamEvent::MessageStart { endpoint, model, .. } => {
                            stream_meter.endpoint = endpoint.clone();
                            stream_meter.response_model = Some(model.clone());
                        }
                        StreamEvent::UsageUpdate { usage } => {
                            stream_meter.usage.merge_cumulative(usage);
                        }
                        StreamEvent::MessageEnd { usage, meta, finish_reason } => {
                            stream_meter.finish_reasons = vec![finish_reason_name(*finish_reason)];
                            stream_meter.response_id.clone_from(&meta.provider_response_id);
                            stream_meter.endpoint = meta.resolved_endpoint.clone();
                            stream_meter.response_model = Some(meta.resolved_model.clone());
                            stream_meter.usage.merge_cumulative(usage);
                            stream_meter.cost = usage.cost_microdollars;
                            stream_meter.usage_final = true;
                            complete = true;
                        }
                        _ => {}
                    }
                    let frames=renderer.render(&ev);
                    if renderer.failed(){stream_meter.status=502; complete=false;}
                    if (complete || renderer.failed()) && let Err(err)=stream_meter.settle(complete).await {
                            tracing::error!(error=%err,"failed settling translated stream");
                            yield Err(std::io::Error::other("stream settlement failed"));
                            return;
                    }
                    for frame in frames {
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(frame));
                    }
                    if complete || renderer.failed(){return;}
                }
                Err(err) => {
                    if let Some(usage) = err.provenance().and_then(|p| p.usage.as_ref()) {
                        stream_meter.usage.merge_cumulative(usage);
                    }
                    let err = GatewayError::Upstream(err);
                    stream_meter.status = err.status().as_u16();
                    stream_meter.error_type = Some(err.code().into());
                    if let Err(err) = stream_meter.settle(false).await {
                        tracing::error!(error = %err, "failed settling translated stream error");
                        yield Err(std::io::Error::other("stream settlement failed"));
                        return;
                    }
                    for frame in renderer.render_error(&err) {
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(frame));
                    }
                    break;
                }
            }
        }
        stream_meter.finish(complete).await;
    };
    let mut resp = Response::new(Body::from_stream(sse_stream));
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    Ok(resp)
}

async fn engine_unary(
    state: Arc<GatewayState>,
    mut meter: Meter,
    #[allow(unused_mut)] mut route: Route,
    dialect: IngressDialect,
    req: ChatRequest,
) -> Result<Response, GatewayError> {
    meter.dispatched().await?;
    let resp = match until_shutdown(&state, state.client.chat(&route.ctx, req)).await {
        Ok(resp) => resp,
        Err(err) => {
            return Err(settle_failure(&state, meter, &route.endpoint_hint, err).await);
        }
    };
    meter
        .settle(Outcome {
            endpoint: resp.meta.resolved_endpoint.clone(),
            response_model: Some(resp.meta.resolved_model.clone()),
            usage: resp.usage.clone(),
            cost: resp.usage.cost_microdollars,
            status: 200,
            response_id: resp.meta.provider_response_id.clone(),
            finish_reasons: vec![finish_reason_name(resp.finish_reason)],
            ..Default::default()
        })
        .await?;
    let response = render_response(dialect, &resp);
    #[cfg(feature = "response-cache")]
    if let Some(access) = route.cache_access.take()
        && resp.finish_reason == connectllm_core::FinishReason::Stop
        && cache::plain_response(&response)
        && resp
            .message
            .content
            .iter()
            .all(|b| matches!(b, connectllm_core::ContentBlock::Text { .. }))
        && let Ok(body) = serde_json::to_vec(&response)
    {
        access.store(&state, &route, body.into(), &resp.usage).await;
    }
    Ok((StatusCode::OK, Json(response)).into_response())
}

/// The engine's finish reason as its snake_case name (`stop`, `length`, `tool_calls`, …).
fn finish_reason_name(reason: connectllm_core::FinishReason) -> String {
    serde_json::to_value(reason)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "unknown".into())
}

/// Drops reasoning state the client sent back in an envelope (see [`envelope`]) when it names
/// a provider none of the request's candidate endpoints issues tokens for.
fn drop_unroutable_reasoning(
    state: &GatewayState,
    ctx: &CallContext,
    dialect: IngressDialect,
    req: &mut ChatRequest,
) {
    let endpoints = state.client.endpoints();
    let ids: Vec<&str> = match &ctx.routing {
        connectllm_core::RoutingPolicy::Pinned { endpoint, .. } => vec![endpoint.as_str()],
        connectllm_core::RoutingPolicy::Smart { fallback_chain, .. } => {
            fallback_chain.iter().map(|(id, _)| id.as_str()).collect()
        }
        _ => Vec::new(),
    };
    let routed: Vec<&str> = ids
        .iter()
        .filter_map(|id| endpoints.get(*id))
        .filter_map(|ep| envelope::token_protocol(ep.protocol).or(ep.custom_protocol.as_deref()))
        .collect();
    let dropped = envelope::drop_unroutable(req, dialect.opaque_protocol(), &routed);
    if dropped > 0 {
        tracing::warn!(
            dropped,
            "dropped reasoning state issued by a provider this request is not routed to"
        );
    }
}

fn select_passthrough_endpoint<'a>(
    state: &'a GatewayState,
    ctx: &CallContext,
    dialect: IngressDialect,
) -> Option<&'a str> {
    let target_proto = dialect.wire_protocol();
    let ep_id = match &ctx.routing {
        connectllm_core::RoutingPolicy::Pinned { endpoint, .. } => endpoint,
        connectllm_core::RoutingPolicy::Smart { fallback_chain, .. } => {
            if fallback_chain.len() != 1 {
                return None;
            }
            &fallback_chain[0].0
        }
        _ => return None,
    };
    let ep = state.client.endpoints().get(ep_id)?;
    (ep.protocol == target_proto && ep.raw.is_some()).then_some(ep.id.as_str())
}

/// Known `anthropic-beta` value prefixes whose extra cost the ledger cannot see: the code
/// execution tool and the skills that run on it are billed by container time, which a response
/// does not report. A request that names one is refused unless the operator lists that exact
/// value in `anthropic_beta_allowlist`, which accepts the cost risk. Every other beta is
/// forwarded as sent: fast mode, 1M context, cache TTLs, compaction, fallbacks and the like
/// are priced from the request's `speed` and the response's usage.
const UNPRICED_BETAS: [&str; 2] = ["code-execution-", "skills-"];

/// Refuses an `anthropic-beta` value that names an [`UNPRICED_BETAS`] entry `beta_allowlist`
/// does not list, with a 400 that names it.
fn check_unpriced_betas(value: &str, beta_allowlist: &[String]) -> Result<(), GatewayError> {
    if let Some(refused) = value.split(',').map(str::trim).find(|b| {
        UNPRICED_BETAS.iter().any(|p| b.starts_with(p)) && !beta_allowlist.iter().any(|a| a == b)
    }) {
        return Err(GatewayError::BadRequest(format!(
            "the `anthropic-beta` value `{refused}` adds a cost this gateway's ledger cannot price (container time); remove it from the request, or ask the operator to list it in `anthropic_beta_allowlist`"
        )));
    }
    Ok(())
}

/// The betas of the request's `anthropic-beta` headers, after the same refusal rule as
/// pass-through. They become [`ChatRequest::provider_betas`] on a translated request.
fn client_betas(
    headers: &HeaderMap,
    beta_allowlist: &[String],
) -> Result<Vec<String>, GatewayError> {
    let mut out = Vec::new();
    for value in headers.get_all("anthropic-beta") {
        let Ok(value) = value.to_str() else { continue };
        check_unpriced_betas(value, beta_allowlist)?;
        out.extend(
            value
                .split(',')
                .map(str::trim)
                .filter(|b| !b.is_empty())
                .map(str::to_string),
        );
    }
    Ok(out)
}

/// Headers forwarded on pass-through.
///
/// `anthropic-beta` goes to the upstream exactly as the client sent it, because a beta that is
/// dropped while the body field it unlocks stays (`context_management`, `thinking.block_binding`
/// and so on) makes the provider fail or ignore the field. The one exception is a beta in
/// [`UNPRICED_BETAS`] that `beta_allowlist` does not list: the request is refused with a 400
/// that names it, and nothing is stripped.
fn filter_passthrough_headers(
    headers: &HeaderMap,
    beta_allowlist: &[String],
) -> Result<Vec<(String, String)>, GatewayError> {
    let mut out = Vec::new();
    for (k, v) in headers {
        let name = k.as_str().to_ascii_lowercase();
        let Ok(val) = v.to_str() else { continue };
        match name.as_str() {
            "anthropic-version" | "content-type" => out.push((name, val.to_string())),
            "anthropic-beta" => {
                check_unpriced_betas(val, beta_allowlist)?;
                out.push((name, val.to_string()));
            }
            _ => {}
        }
    }
    Ok(out)
}

#[cfg(test)]
mod boundary_tests {
    use super::*;
    use crate::ledger::LedgerKey;

    fn state(keys: Vec<VirtualKeyConfig>) -> Arc<GatewayState> {
        let client = Client::builder()
            .register_endpoint(EndpointEntry::custom("a", "test"))
            .register_endpoint(EndpointEntry::custom("b", "test"))
            .build();
        let ledger = AuditLedger::open_in_memory(LedgerKey::generate().unwrap()).unwrap();
        Arc::new(GatewayState::new(
            client,
            VirtualKeyStore::new(keys),
            ledger,
        ))
    }

    #[tokio::test]
    async fn cached_inventory_is_filtered_for_each_tenant() {
        let key = |id: &str, model: &str| {
            let mut k = VirtualKeyConfig::from_plaintext(id, id);
            k.allowed_endpoints.push(id.to_string());
            k.allowed_models.push(model.to_string());
            k
        };
        let state = state(vec![key("a", "one"), key("b", "two")]);
        *state.model_cache.write().await = Some((
            Instant::now(),
            vec![
                json!({"id":"one","endpoint":"a"}),
                json!({"id":"two","endpoint":"a"}),
                json!({"id":"two","endpoint":"b"}),
                json!({"id":"one","endpoint":"b"}),
                json!({"id":"one"}),
            ],
        ));
        for (id, model) in [("a", "one"), ("b", "two")] {
            let mut headers = HeaderMap::new();
            headers.insert("x-api-key", HeaderValue::from_static(id));
            let result = list_models(
                State(state.clone()),
                headers,
                Query(ListModelsQuery { live: None }),
            )
            .await
            .unwrap();
            assert_eq!(result.0["data"], json!([{"id":model,"endpoint":id}]));
        }
    }

    #[test]
    fn pass_through_forwards_betas_as_sent_and_refuses_unpriced_ones_an_operator_has_not_listed() {
        let beta_of = |sent: &'static str, allowlist: &[String]| {
            let mut headers = HeaderMap::new();
            headers.insert("anthropic-beta", HeaderValue::from_static(sent));
            filter_passthrough_headers(&headers, allowlist).map(|out| {
                out.into_iter()
                    .find(|(name, _)| name == "anthropic-beta")
                    .map(|(_, value)| value)
            })
        };
        // Known priced betas, a future beta and odd spacing all go through byte for byte, with
        // an empty list or a list that names something else.
        let sent =
            "thinking-binding-controls-2026-08-01, fast-mode-2026-02-01,future-beta-2099-01-01";
        assert_eq!(beta_of(sent, &[]).unwrap().as_deref(), Some(sent));
        assert_eq!(
            beta_of(sent, &["other".to_string()]).unwrap().as_deref(),
            Some(sent)
        );
        // A beta the ledger cannot price is refused by name, unless the operator lists it.
        let unpriced = "context-management-2025-06-27, code-execution-2025-08-25";
        let err = beta_of(unpriced, &[]).unwrap_err();
        assert!(
            matches!(&err, GatewayError::BadRequest(m) if m.contains("code-execution-2025-08-25")),
            "{err:?}"
        );
        let listed = ["code-execution-2025-08-25".to_string()];
        assert_eq!(
            beta_of(unpriced, &listed).unwrap().as_deref(),
            Some(unpriced)
        );
        // Listing one version does not allow another.
        assert!(beta_of("skills-2025-10-02", &listed).is_err());
    }

    #[tokio::test]
    async fn prebound_keyless_listener_must_be_loopback() {
        let socket = tokio::net::TcpListener::bind("0.0.0.0:0").await.unwrap();
        let result = serve_listener(socket, state(vec![]), std::future::ready(())).await;
        assert!(result.unwrap_err().contains("non-loopback"));
    }
}
