//! Regression tests for the gateway security, limits, metering and ledger fixes.

mod common;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use bytes::Bytes;
use common::{mem_ledger, read_body_json, read_body_text};
use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, DiscoveredModel,
    EmbeddingModel, EmbeddingRequest, EmbeddingResponse, FinishReason, LlmError, Message,
    ModelCapabilities, ModelDiscovery, ModelPricing, RawHttpRequest, RawHttpResponse,
    RawHttpStreamResponse, RawTransport, ResponseMeta, StreamEvent, TokenCountModel,
    TokenCountRequest, TokenCountResponse, Usage, WireProtocol,
};
use connectllm_engine::pii::PiiPolicy;
use connectllm_engine::{Client, EndpointEntry};
use connectllm_gateway::{
    AuditLedger, EndpointConfig, GatewayState, LedgerError, LedgerKey, ProviderRegistry,
    ServerLimits, VerifyMode, VirtualKeyConfig, VirtualKeyStore, build_router, serve,
    serve_listener,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

// ---------------------------------------------------------------------------------------------
// Helpers and mocks
// ---------------------------------------------------------------------------------------------

fn post_json(uri: &str, body: impl Into<Body>) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.into())
        .unwrap()
}

fn post_with(uri: &str, headers: &[(&str, &str)], body: impl Into<Body>) -> Request<Body> {
    let mut b = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    b.body(body.into()).unwrap()
}

/// A request body that sends one chunk and then never finishes.
fn never_ending_body(first: &'static [u8]) -> Body {
    let s =
        futures_util::stream::once(
            async move { Ok::<_, std::io::Error>(Bytes::from_static(first)) },
        )
        .chain(futures_util::stream::pending());
    Body::from_stream(s)
}

/// Waits for detached ledger writes (from `Drop`) to land.
async fn wait_for_events(ledger: &AuditLedger, n: u64) {
    for _ in 0..100 {
        if ledger.event_count().await.unwrap() >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("ledger never reached {n} events");
}

#[derive(Default)]
struct Recorded {
    paths: Vec<String>,
    headers: Vec<Vec<(String, String)>>,
    bodies: Vec<Value>,
    /// The `traceparent` each call's context carried (the HTTP transport sends it as a header).
    traceparents: Vec<Option<String>>,
}

type UnaryScript = Box<dyn Fn(&Value) -> (u16, Bytes) + Send + Sync>;
type StreamScript = Box<dyn Fn(&Value) -> Vec<&'static str> + Send + Sync>;

/// Raw pass-through upstream whose responses are produced by closures.
struct ScriptedRaw {
    seen: Mutex<Recorded>,
    unary: UnaryScript,
    stream: StreamScript,
    hang_after_stream: bool,
}

impl ScriptedRaw {
    fn new(
        unary: impl Fn(&Value) -> (u16, Bytes) + Send + Sync + 'static,
        stream: impl Fn(&Value) -> Vec<&'static str> + Send + Sync + 'static,
    ) -> Self {
        Self {
            seen: Mutex::new(Recorded::default()),
            unary: Box::new(unary),
            stream: Box::new(stream),
            hang_after_stream: false,
        }
    }

    fn record(&self, ctx: &CallContext, req: &RawHttpRequest) -> Value {
        let body: Value =
            serde_json::from_slice(req.body.as_deref().unwrap_or_default()).unwrap_or(json!({}));
        let mut seen = self.seen.lock().unwrap();
        seen.paths.push(req.relative_path.clone());
        seen.headers.push(req.headers.clone());
        seen.bodies.push(body.clone());
        seen.traceparents.push(ctx.traceparent.clone());
        body
    }
}

impl RawTransport for ScriptedRaw {
    fn send_raw<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        let body = self.record(ctx, &req);
        let (status, bytes) = (self.unary)(&body);
        Box::pin(async move {
            Ok(RawHttpResponse {
                status,
                headers: vec![],
                body: bytes,
            })
        })
    }

    fn send_raw_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        let body = self.record(ctx, &req);
        let chunks: Vec<Result<Bytes, LlmError>> = (self.stream)(&body)
            .into_iter()
            .map(|c| Ok(Bytes::from_static(c.as_bytes())))
            .collect();
        let hang = self.hang_after_stream;
        Box::pin(async move {
            let base = futures_util::stream::iter(chunks);
            let stream: BoxStream<'static, Result<Bytes, LlmError>> = if hang {
                Box::pin(base.chain(futures_util::stream::pending()))
            } else {
                Box::pin(base)
            };
            Ok(RawHttpStreamResponse {
                status: 200,
                headers: vec![],
                stream,
            })
        })
    }
}

/// Engine-path chat model that waits, then reports a fixed usage and cost.
struct SlowChat {
    delay: Duration,
    cost: u64,
    calls: AtomicUsize,
}

impl ChatModel for SlowChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some(ModelCapabilities::default())
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            tokio::time::sleep(self.delay).await;
            Ok({
                let mut resp = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 10;
                    usage.output_tokens = 10;
                    usage.cost_microdollars = Some(self.cost);
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    // Random hexadecimal IDs can contain a nine-digit run that
                    // the retention scanner correctly treats as a possible SSN.
                    meta.provider_response_id = Some("chatcmpl-fixture".into());
                    meta.resolved_endpoint = "slow".into();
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
        Box::pin(async { Err(LlmError::unsupported("stream", "slow", "")) })
    }
}

struct FixedEmbed;

impl EmbeddingModel for FixedEmbed {
    fn embed<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            Ok({
                let mut resp = EmbeddingResponse::default();
                resp.embeddings = req.inputs.iter().map(|_| vec![0.5, 0.5]).collect();
                resp.dimensions = 2;
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 7;
                    usage.cost_microdollars = Some(11);
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = "gem".into();
                    meta.resolved_model = req.model;
                    meta
                };
                resp
            })
        })
    }
}

struct FixedCount;

impl TokenCountModel for FixedCount {
    fn count_tokens<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async {
            Ok({
                let mut resp = TokenCountResponse::default();
                resp.input_tokens = 42;
                resp
            })
        })
    }
}

struct CountingDiscovery(AtomicUsize);

impl ModelDiscovery for CountingDiscovery {
    fn list_models<'a>(
        &'a self,
        _ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            Ok(vec![{
                let mut model = DiscoveredModel::default();
                model.id = "live-1".into();
                model
            }])
        })
    }
}

fn anthropic_ok_unary(body: &Value) -> (u16, Bytes) {
    let out = json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [{ "type": "text", "text": "ok" }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 12, "output_tokens": 6 }
    });
    (200, Bytes::from(serde_json::to_vec(&out).unwrap()))
}

fn no_stream(_: &Value) -> Vec<&'static str> {
    Vec::new()
}

fn raw_endpoint(id: &str, protocol: WireProtocol, raw: Arc<ScriptedRaw>) -> EndpointEntry {
    let mut ep = EndpointEntry::new(id, protocol);
    ep.raw = Some(raw);
    ep.chat = Some(Arc::new(SlowChat {
        delay: Duration::ZERO,
        cost: 0,
        calls: AtomicUsize::new(0),
    }));
    ep.zdr = true;
    ep
}

fn keyed_state(client: Client, keys: Vec<VirtualKeyConfig>) -> GatewayState {
    GatewayState::new(client, VirtualKeyStore::new(keys), mem_ledger())
}

// ---------------------------------------------------------------------------------------------
// 1. Authentication before the body is read
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn unauthenticated_deeply_nested_body_is_rejected_without_reading_it() {
    let client = Client::builder().build();
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("k", "vk_secret")],
    ));
    let app = build_router(state);
    // 100k nested arrays, and the body never finishes: parsing (or even reading) it would hang.
    let nested: &'static [u8] = Box::leak("[".repeat(100_000).into_bytes().into_boxed_slice());
    for uri in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/responses",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/messages/count_tokens",
        "/v1/responses/input_tokens",
        "/v1beta/models/gemini-2.5-pro:generateContent",
        "/v1beta/models/gemini-2.5-pro:embedContent",
    ] {
        let req = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header("content-type", "application/json")
            .body(never_ending_body(nested))
            .unwrap();
        let resp = tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(req))
            .await
            .unwrap_or_else(|_| panic!("{uri} read the body before authenticating"))
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{uri}");
    }
}

#[tokio::test]
async fn body_size_and_read_time_are_limited() {
    let client = Client::builder().build();
    let mut state = keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("k", "vk_secret")],
    );
    state.limits = {
        let mut limits = ServerLimits::default();
        limits.max_body_bytes = 1024;
        limits.body_read_timeout = Duration::from_millis(200);
        limits
    };
    let app = build_router(Arc::new(state));

    let big = format!(r#"{{"model":"m","input":"{}"}}"#, "a".repeat(4096));
    let resp = app
        .clone()
        .oneshot(post_with(
            "/v1/embeddings",
            &[("authorization", "Bearer vk_secret")],
            big,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .header("authorization", "Bearer vk_secret")
        .body(never_ending_body(b"{"))
        .unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(5), app.oneshot(req))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::REQUEST_TIMEOUT);
}

// ---------------------------------------------------------------------------------------------
// 2. Server timeouts and limits
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn slow_headers_are_cut_off_by_the_header_read_timeout() {
    let mut state = GatewayState::new(
        Client::builder().build(),
        VirtualKeyStore::default(),
        mem_ledger(),
    );
    state.limits.header_read_timeout = Duration::from_millis(200);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_listener(listener, Arc::new(state), async {
        let _ = stop_rx.await;
    }));

    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    conn.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n")
        .await
        .unwrap();
    let mut buf = [0u8; 256];
    let read = tokio::time::timeout(Duration::from_secs(5), conn.read(&mut buf))
        .await
        .expect("server kept a slow-header connection open");
    // Closed (0 bytes), reset, or an error response: anything but a hang.
    let _ = read;

    // A normal request on a fresh connection still works.
    let mut ok = tokio::net::TcpStream::connect(addr).await.unwrap();
    ok.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut resp = String::new();
    ok.read_to_string(&mut resp).await.unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

    let _ = stop_tx.send(());
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn concurrent_request_limit_and_request_timeout_apply() {
    let raw = Arc::new({
        let mut r = ScriptedRaw::new(anthropic_ok_unary, |_| {
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
            ]
        });
        r.hang_after_stream = true;
        r
    });
    let slow = Arc::new(SlowChat {
        delay: Duration::from_secs(30),
        cost: 0,
        calls: AtomicUsize::new(0),
    });
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ant", WireProtocol::AnthropicMessages, raw))
        .register_endpoint(
            EndpointEntry::custom("slow", "slow")
                .with_chat(slow)
                .with_zdr(true),
        )
        .build();
    let mut state = GatewayState::new(client, VirtualKeyStore::default(), mem_ledger());
    state.limits.max_concurrent_requests = 1;
    state.limits.request_timeout = Duration::from_millis(300);
    let app = build_router(Arc::new(state));

    // A held-open stream occupies the only slot until its body is dropped.
    let stream_resp = app
        .clone()
        .oneshot(post_with(
            "/v1/messages",
            &[("x-connectllm-endpoint", "ant")],
            r#"{"model":"claude-sonnet-4-6","max_tokens":5,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let busy = app
        .clone()
        .oneshot(post_json("/v1/chat/completions", "{}"))
        .await
        .unwrap();
    assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(busy.headers().contains_key("retry-after"));
    drop(stream_resp);

    let timed_out = app
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-connectllm-endpoint", "slow")],
            r#"{"model":"slow-model","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(timed_out.status(), StatusCode::GATEWAY_TIMEOUT);
}

// ---------------------------------------------------------------------------------------------
// 3. Keyless mode
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn keyless_mode_rejects_foreign_hosts_and_non_json_posts() {
    let state = Arc::new(GatewayState::new(
        Client::builder().build(),
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app = build_router(state.clone());

    let get = |host: &'static str| {
        Request::builder()
            .uri("/v1/models")
            .header("host", host)
            .body(Body::empty())
            .unwrap()
    };
    for host in [
        "evil.example:8080",
        "attacker.test",
        "10.0.0.5:8080",
        "localhost.evil.example",
    ] {
        let resp = app.clone().oneshot(get(host)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{host}");
    }
    for host in [
        "localhost:8080",
        "127.0.0.1:8080",
        "[::1]:8080",
        "localhost",
    ] {
        let resp = app.clone().oneshot(get(host)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{host}");
    }

    let text_plain = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("host", "localhost:8080")
        .header("content-type", "text/plain")
        .body(Body::from(r#"{"model":"m","messages":[]}"#))
        .unwrap();
    let resp = app.clone().oneshot(text_plain).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let err = serve("0.0.0.0:0".parse().unwrap(), state)
        .await
        .unwrap_err();
    assert!(err.contains("non-loopback"), "{err}");
}

// ---------------------------------------------------------------------------------------------
// 4. Gemini route
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn gemini_route_validates_model_and_action_and_builds_the_upstream_path() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| {
            (
                200,
                Bytes::from_static(br#"{"candidates":[],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}"#),
            )
        },
        |_| {
            vec![
                "data: {\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2}}\n\n",
            ]
        },
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint(
            "gem",
            WireProtocol::GeminiGenerate,
            raw.clone(),
        ))
        .build();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app = build_router(state.clone());
    let body = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
    let hdr = [("x-connectllm-endpoint", "gem")];

    for (uri, want) in [
        // `%3F` used to turn a streaming call into a unary one with extra query parameters.
        (
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent%3Falt=json",
            StatusCode::NOT_FOUND,
        ),
        (
            "/v1beta/models/gemini-2.5-pro%3Fx=1:generateContent",
            StatusCode::BAD_REQUEST,
        ),
        ("/v1beta/models/..:generateContent", StatusCode::BAD_REQUEST),
        (
            "/v1beta/models/a%2Fb:generateContent",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1beta/models/a%5Cb:generateContent",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1beta/models/a%23b:generateContent",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1beta/models/a%25b:generateContent",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1beta/models/a%0Ab:generateContent",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1beta/models/gemini-2.5-pro:batchEmbedContents",
            StatusCode::NOT_FOUND,
        ),
        ("/v1beta/models/gemini-2.5-pro", StatusCode::NOT_FOUND),
    ] {
        let resp = app
            .clone()
            .oneshot(post_with(uri, &hdr, body))
            .await
            .unwrap();
        assert_eq!(resp.status(), want, "{uri}");
    }
    assert!(
        raw.seen.lock().unwrap().paths.is_empty(),
        "rejected calls reached the upstream"
    );

    let unary = app
        .clone()
        .oneshot(post_with(
            "/v1beta/models/gemini-2.5-pro:generateContent",
            &hdr,
            body,
        ))
        .await
        .unwrap();
    assert_eq!(unary.status(), StatusCode::OK);
    let stream = app
        .clone()
        .oneshot(post_with(
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent",
            &hdr,
            body,
        ))
        .await
        .unwrap();
    assert_eq!(stream.status(), StatusCode::OK);
    let _ = read_body_text(stream).await;
    let paths = raw.seen.lock().unwrap().paths.clone();
    assert_eq!(
        paths,
        vec![
            "/models/gemini-2.5-pro:generateContent".to_string(),
            "/models/gemini-2.5-pro:streamGenerateContent?alt=sse".to_string(),
        ]
    );
}

// ---------------------------------------------------------------------------------------------
// 5. Pass-through usage
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn openai_streaming_passthrough_without_include_usage_is_still_billed() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| (200, Bytes::new()),
        |body| {
            let mut chunks = vec![
                "data: {\"id\":\"c1\",\"model\":\"gpt-5.4-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
            ];
            if body["stream_options"]["include_usage"] == json!(true) {
                chunks.push("data: {\"id\":\"c1\",\"model\":\"gpt-5.4-mini\",\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":500,\"total_tokens\":1500}}\n\n");
            }
            chunks.push("data: [DONE]\n\n");
            chunks
        },
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("oai", WireProtocol::OpenAiChat, raw.clone()))
        .build();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app = build_router(state.clone());

    let resp = app
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-connectllm-endpoint", "oai")],
            r#"{"model":"gpt-5.4-mini","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = read_body_text(resp).await;
    // The forced usage chunk (empty `choices`) is metered but not relayed to a client that
    // turned usage off; the content and the terminator are.
    assert!(!text.contains(r#""choices":[]"#), "{text}");
    assert!(text.contains(r#""content":"hello""#), "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    assert_eq!(
        raw.seen.lock().unwrap().bodies[0]["stream_options"]["include_usage"],
        json!(true)
    );

    let summary = state.ledger.summary_by_key().await.unwrap();
    // 1000 input at $0.75/M plus 500 output at $4.50/M = 3000 microdollars.
    assert_eq!(summary[0].spent_microdollars, 3000);

    // A client that asked for usage gets the usage chunk.
    let resp = build_router(state.clone())
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-connectllm-endpoint", "oai")],
            r#"{"model":"gpt-5.4-mini","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    let text = read_body_text(resp).await;
    assert!(
        text.contains(r#""choices":[],"usage":{"prompt_tokens":1000"#),
        "{text}"
    );
}

#[tokio::test]
async fn unary_passthrough_with_unreadable_success_body_is_a_billed_protocol_error() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| (200, Bytes::from_static(b"<html>not json</html>")),
        no_stream,
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ant", WireProtocol::AnthropicMessages, raw))
        .build();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app = build_router(state.clone());
    let resp = app
        .oneshot(post_with(
            "/v1/messages",
            &[("x-connectllm-endpoint", "ant")],
            r#"{"model":"claude-sonnet-4-6","max_tokens":10,"messages":[{"role":"user","content":"hello there"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    let summary = state.ledger.summary_by_key().await.unwrap();
    assert!(summary[0].spent_microdollars > 0, "{summary:?}");
}

// ---------------------------------------------------------------------------------------------
// 6. Budgets
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn concurrent_calls_cannot_overspend_a_budget() {
    let slow = Arc::new(SlowChat {
        delay: Duration::from_millis(150),
        cost: 1000,
        calls: AtomicUsize::new(0),
    });
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("slow", "slow")
                .with_chat(slow.clone())
                .with_zdr(true),
        )
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    let cap = 5_000;
    key.max_budget_microdollars = Some(cap);
    let state = Arc::new(keyed_state(client, vec![key]));
    let app = build_router(state.clone());

    // claude-sonnet-4-6 at 100 max tokens reserves about 1,500 microdollars per call.
    let body = r#"{"model":"claude-sonnet-4-6","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}"#;
    let mut tasks = Vec::new();
    for _ in 0..20 {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            app.oneshot(post_with(
                "/v1/messages",
                &[
                    ("x-api-key", "vk_tenant"),
                    ("x-connectllm-endpoint", "slow"),
                ],
                body,
            ))
            .await
            .unwrap()
            .status()
        }));
    }
    let mut ok = 0;
    let mut limited = 0;
    for t in tasks {
        match t.await.unwrap() {
            StatusCode::OK => ok += 1,
            StatusCode::TOO_MANY_REQUESTS => limited += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    let spent = state.ledger.key_spent_microdollars("tenant").await.unwrap();
    assert!(spent <= cap, "spent {spent} over cap {cap}");
    assert!(ok >= 1 && limited >= 1, "ok={ok} limited={limited}");
    assert_eq!(slow.calls.load(Ordering::SeqCst), ok);
}

#[tokio::test]
async fn budgeted_keys_fail_closed_on_unpriced_models_unless_a_fallback_price_exists() {
    let slow = Arc::new(SlowChat {
        delay: Duration::ZERO,
        cost: 5,
        calls: AtomicUsize::new(0),
    });
    let make_client = || {
        Client::builder()
            .register_endpoint(
                EndpointEntry::custom("slow", "slow")
                    .with_chat(slow.clone())
                    .with_zdr(true),
            )
            .build()
    };
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.max_budget_microdollars = Some(1_000_000);
    let body = r#"{"model":"mystery-model-9","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#;
    let hdr = [
        ("x-api-key", "vk_tenant"),
        ("x-connectllm-endpoint", "slow"),
    ];

    let app = build_router(Arc::new(keyed_state(make_client(), vec![key.clone()])));
    let resp = app
        .oneshot(post_with("/v1/messages", &hdr, body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    assert!(read_body_text(resp).await.contains("no price"));

    let mut state = keyed_state(make_client(), vec![key]);
    state.fallback_pricing = Some({
        let mut pricing = ModelPricing::default();
        pricing.input_micros_per_1m = 1_000_000;
        pricing.output_micros_per_1m = 1_000_000;
        pricing
    });
    let app = build_router(Arc::new(state));
    let resp = app
        .oneshot(post_with("/v1/messages", &hdr, body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn tpm_limit_uses_the_input_estimate_plus_max_output_tokens() {
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("slow", "slow")
                .with_chat(Arc::new(SlowChat {
                    delay: Duration::ZERO,
                    cost: 0,
                    calls: AtomicUsize::new(0),
                }))
                .with_zdr(true),
        )
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.tpm_limit = Some(500);
    let app = build_router(Arc::new(keyed_state(client, vec![key])));
    let hdr = [
        ("x-api-key", "vk_tenant"),
        ("x-connectllm-endpoint", "slow"),
    ];
    let small = r#"{"model":"claude-sonnet-4-6","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}"#;
    let resp = app
        .clone()
        .oneshot(post_with("/v1/messages", &hdr, small))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // The 20 settled tokens plus a 1,000-token output reservation (capped at the 500 limit)
    // do not fit, so the window must drain first.
    let big = r#"{"model":"claude-sonnet-4-6","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}"#;
    let resp = app
        .oneshot(post_with("/v1/messages", &hdr, big))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry: u64 = resp.headers()["retry-after"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!((1..=60).contains(&retry), "retry-after {retry}");
}

#[tokio::test]
async fn tpm_below_the_default_output_reservation_still_admits_on_a_fresh_window() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| {
            (200, Bytes::from_static(br#"{"model":"local-x","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#))
        },
        no_stream,
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ep", WireProtocol::OpenAiChat, raw.clone()))
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
    key.tpm_limit = Some(8_000);
    let app = build_router(Arc::new(keyed_state(client, vec![key])));
    // No `max_tokens`: the 8,192-token default output reservation exceeds the limit on its own.
    let res = app
        .clone()
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-api-key", "fixture")],
            r#"{"model":"local-x","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(
        res.status(),
        StatusCode::OK,
        "{}",
        read_body_text(res).await
    );

    // An input that alone exceeds the limit can never be admitted: 400, not a retryable 429.
    let huge = json!({
        "model": "local-x",
        "messages": [{"role": "user", "content": "x".repeat(40_000)}],
    })
    .to_string();
    let res = app
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-api-key", "fixture")],
            huge,
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert!(!res.headers().contains_key("retry-after"));
    let body: Value = serde_json::from_str(&read_body_text(res).await).unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("tpm_limit"),
        "{body}"
    );
    assert_eq!(raw.seen.lock().unwrap().bodies.len(), 1);
}

#[tokio::test]
async fn client_disconnect_mid_stream_is_still_billed() {
    let raw = Arc::new({
        let mut r = ScriptedRaw::new(anthropic_ok_unary, |_| {
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":1}}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"0123456789012345678901234567890123456789\"}}\n\n",
            ]
        });
        r.hang_after_stream = true;
        r
    });
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ant", WireProtocol::AnthropicMessages, raw))
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.max_budget_microdollars = Some(10_000_000);
    let state = Arc::new(keyed_state(client, vec![key]));
    let app = build_router(state.clone());

    let resp = app
        .oneshot(post_with(
            "/v1/messages",
            &[("x-api-key", "vk_tenant"), ("x-connectllm-endpoint", "ant")],
            r#"{"model":"claude-sonnet-4-6","max_tokens":1000,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    let mut body = resp.into_body().into_data_stream();
    let mut seen = String::new();
    while !seen.contains("0123456789") {
        let chunk = body.next().await.unwrap().unwrap();
        seen.push_str(&String::from_utf8_lossy(&chunk));
    }
    drop(body);

    wait_for_events(&state.ledger, 1).await;
    // 1000 input tokens at $3/M = 3000; 40 generated chars ~ 10 output tokens at $15/M = 150.
    let spent = state.ledger.key_spent_microdollars("tenant").await.unwrap();
    assert_eq!(spent, 3_150);
}

#[tokio::test]
async fn gemini_embed_content_and_token_counts_are_metered_and_audited() {
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("gem", WireProtocol::GeminiGenerate)
                .with_embeddings(Arc::new(FixedEmbed))
                .with_token_count(Arc::new(FixedCount))
                .with_zdr(true),
        )
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.rpm_limit = Some(3);
    let state = Arc::new(keyed_state(client, vec![key]));
    let app = build_router(state.clone());
    let hdr = [
        ("x-goog-api-key", "vk_tenant"),
        ("x-connectllm-endpoint", "gem"),
    ];

    let resp = app
        .clone()
        .oneshot(post_with(
            "/v1beta/models/text-embedding-004:embedContent",
            &hdr,
            r#"{"content":{"parts":[{"text":"embed me"}]}}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = app
        .clone()
        .oneshot(post_with(
            "/v1/messages/count_tokens",
            &hdr,
            r#"{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = app
        .clone()
        .oneshot(post_with(
            "/v1/responses/input_tokens",
            &hdr,
            r#"{"model":"gpt-5.4-mini","input":"hi"}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // The RPM limit counts token-count calls too.
    let resp = app
        .oneshot(post_with(
            "/v1beta/models/gemini-2.5-pro:countTokens",
            &hdr,
            r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

    assert_eq!(state.ledger.event_count().await.unwrap(), 3);
    assert_eq!(
        state.ledger.key_spent_microdollars("tenant").await.unwrap(),
        11
    );
}

// ---------------------------------------------------------------------------------------------
// 7. Ledger
// ---------------------------------------------------------------------------------------------

fn entry(n: u64, key: &str, cost: u64) -> connectllm_gateway::AuditEntry {
    let mut entry = connectllm_gateway::AuditEntry::default();
    entry.timestamp_ms = 1_000 + n;
    entry.request_id = format!("gw_{n}");
    entry.key_id = key.into();
    entry.ingress_dialect = "openai_chat".into();
    entry.endpoint = "ep".into();
    entry.model = "m".into();
    entry.input_tokens = 10;
    entry.output_tokens = 5;
    entry.cost_microdollars = cost;
    entry.latency_ms = 3;
    entry.status = 200;
    entry.zdr = true;
    entry
}

async fn seeded_ledger(dir: &std::path::Path, key: &LedgerKey) -> std::path::PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("ledger.db");
    let _ = std::fs::remove_file(&path);
    let ledger = AuditLedger::open(&path, key.clone()).unwrap();
    for n in 1..=3 {
        ledger.record(entry(n, "tenant", 100)).await.unwrap();
    }
    path
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("connectllm_{name}_{}", std::process::id()))
}

#[tokio::test]
async fn ledger_detects_edited_rows_deleted_rows_and_reset_spend() {
    let key = LedgerKey::generate().unwrap();

    // Triggers stop plain SQL edits and deletes.
    let dir = temp_dir("ledger_triggers");
    let path = seeded_ledger(&dir, &key).await;
    let raw = rusqlite::Connection::open(&path).unwrap();
    assert!(
        raw.execute("UPDATE audit_events SET cost_microdollars = 0", [])
            .is_err()
    );
    assert!(raw.execute("DELETE FROM audit_events", []).is_err());
    // There is no spend table to reset: spend is the sum of chained events.
    assert!(raw.execute("DELETE FROM virtual_key_spend", []).is_err());
    drop(raw);
    let ledger = AuditLedger::open(&path, key.clone()).unwrap();
    assert_eq!(ledger.key_spent_microdollars("tenant").await.unwrap(), 300);
    assert_eq!(
        ledger.verify(VerifyMode::Full).await.unwrap().event_count,
        3
    );
    drop(ledger);

    // Editing a row (with the triggers dropped) breaks its MAC.
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute_batch(
        "DROP TRIGGER audit_events_no_update; DROP TRIGGER audit_events_no_delete;
         UPDATE audit_events SET cost_microdollars = 0 WHERE id = 2;",
    )
    .unwrap();
    drop(raw);
    let ledger = AuditLedger::open(&path, key.clone()).unwrap();
    assert!(matches!(
        ledger.verify(VerifyMode::Full).await,
        Err(LedgerError::ChainBroken(_))
    ));
    drop(ledger);

    // Deleting the newest row is caught by the head row.
    let path = seeded_ledger(&temp_dir("ledger_delete_newest"), &key).await;
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute_batch(
        "DROP TRIGGER audit_events_no_delete; DELETE FROM audit_events WHERE id = 3;",
    )
    .unwrap();
    drop(raw);
    let ledger = AuditLedger::open(&path, key.clone()).unwrap();
    assert!(matches!(
        ledger.verify(VerifyMode::Full).await,
        Err(LedgerError::ChainBroken(_))
    ));
    drop(ledger);

    // Wiping events and resetting the head without the key is caught when the ledger opens.
    let path = seeded_ledger(&temp_dir("ledger_reset"), &key).await;
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute_batch(
        "DROP TRIGGER audit_events_no_delete; DELETE FROM audit_events;
         UPDATE ledger_head SET seq = 0, entry_hash = '0000000000000000000000000000000000000000000000000000000000000000';",
    )
    .unwrap();
    drop(raw);
    assert!(AuditLedger::open(&path, key.clone()).is_err());

    // A different key cannot open (or extend) the ledger.
    let path = seeded_ledger(&temp_dir("ledger_wrong_key"), &key).await;
    assert!(AuditLedger::open(&path, LedgerKey::generate().unwrap()).is_err());

    for name in [
        "ledger_triggers",
        "ledger_delete_newest",
        "ledger_reset",
        "ledger_wrong_key",
    ] {
        let _ = std::fs::remove_dir_all(temp_dir(name));
    }
    let _ = dir;
}

#[tokio::test]
async fn ledger_refuses_unknown_schema_versions() {
    let dir = temp_dir("ledger_schema");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("old.db");
    let _ = std::fs::remove_file(&path);
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute_batch("CREATE TABLE audit_events (id INTEGER PRIMARY KEY);")
        .unwrap();
    drop(raw);
    let err = AuditLedger::open(&path, LedgerKey::generate().unwrap())
        .err()
        .unwrap();
    assert!(matches!(err, LedgerError::Schema(_)), "{err}");

    let _ = std::fs::remove_file(&path);
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute_batch("PRAGMA user_version = 99;").unwrap();
    drop(raw);
    assert!(matches!(
        AuditLedger::open(&path, LedgerKey::generate().unwrap()),
        Err(LedgerError::Schema(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn ledger_write_failure_fails_the_request() {
    let dir = temp_dir("ledger_write_fail");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ledger.db");
    let _ = std::fs::remove_file(&path);
    let key = LedgerKey::generate().unwrap();
    let ledger = AuditLedger::open(&path, key).unwrap();

    // Another writer takes the next sequence number, so the gateway's append fails.
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute(
        "INSERT INTO audit_events VALUES (1, 0, 'x', 'x', 'x', 'x', 'x', 0, 0, 0, 0, 0, 0, 200, 0, 0, 'x', 'x', NULL)",
        [],
    )
    .unwrap();
    drop(raw);

    let raw_up = Arc::new(ScriptedRaw::new(anthropic_ok_unary, no_stream));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ant", WireProtocol::AnthropicMessages, raw_up))
        .build();
    let app = build_router(Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::default(),
        ledger,
    )));
    let resp = app
        .oneshot(post_with(
            "/v1/messages",
            &[("x-connectllm-endpoint", "ant")],
            r#"{"model":"claude-sonnet-4-6","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn admin_ledger_verifies_incrementally_by_default_and_fully_on_request() {
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("slow", "slow")
                .with_chat(Arc::new(SlowChat {
                    delay: Duration::ZERO,
                    cost: 1,
                    calls: AtomicUsize::new(0),
                }))
                .with_zdr(true),
        )
        .build();
    let mut admin = VirtualKeyConfig::from_plaintext("admin", "vk_admin");
    admin.is_admin = true;
    let app = build_router(Arc::new(keyed_state(client, vec![admin])));
    let hdr = [
        ("authorization", "Bearer vk_admin"),
        ("x-connectllm-endpoint", "slow"),
    ];
    let chat = r#"{"model":"claude-sonnet-4-6","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}"#;
    let get = |uri: &str| {
        Request::builder()
            .uri(uri)
            .header("authorization", "Bearer vk_admin")
            .body(Body::empty())
            .unwrap()
    };

    for _ in 0..2 {
        app.clone()
            .oneshot(post_with("/v1/messages", &hdr, chat))
            .await
            .unwrap();
    }
    let first: Value = serde_json::from_str(
        &read_body_text(app.clone().oneshot(get("/v1/admin/ledger")).await.unwrap()).await,
    )
    .unwrap();
    assert_eq!(first["chain_valid"], true);
    assert_eq!(first["newly_verified"], 2);
    app.clone()
        .oneshot(post_with("/v1/messages", &hdr, chat))
        .await
        .unwrap();
    let second: Value = serde_json::from_str(
        &read_body_text(app.clone().oneshot(get("/v1/admin/ledger")).await.unwrap()).await,
    )
    .unwrap();
    assert_eq!(second["newly_verified"], 1);
    assert_eq!(second["event_count"], 3);
    let full: Value = serde_json::from_str(
        &read_body_text(
            app.oneshot(get("/v1/admin/ledger?verify=full"))
                .await
                .unwrap(),
        )
        .await,
    )
    .unwrap();
    assert_eq!(full["newly_verified"], 3);
}

// ---------------------------------------------------------------------------------------------
// 8. /metrics and /v1/models
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn metrics_need_admin_or_metrics_token_and_bound_model_labels() {
    let local = Arc::new(SlowChat {
        delay: Duration::ZERO,
        cost: 0,
        calls: AtomicUsize::new(0),
    });
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("local", "local")
                .with_chat(local)
                .with_local(true)
                .with_zdr(true),
        )
        .build();
    let mut admin = VirtualKeyConfig::from_plaintext("admin", "vk_admin");
    admin.is_admin = true;
    let user = VirtualKeyConfig::from_plaintext("user", "vk_user");
    let mut state = keyed_state(client, vec![admin, user]);
    let token_digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, b"metrics-token-123");
    state.metrics_token_sha256 = Some(
        token_digest
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    );
    let app = build_router(Arc::new(state));

    let resp = app
        .clone()
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("authorization", "Bearer vk_user")],
            format!(
                r#"{{"model":"attacker-{}","messages":[{{"role":"user","content":"hi"}}]}}"#,
                "x".repeat(300)
            ),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let get = |auth: Option<&str>| {
        let mut b = Request::builder().uri("/metrics");
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        b.body(Body::empty()).unwrap()
    };
    assert_eq!(
        app.clone().oneshot(get(None)).await.unwrap().status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        app.clone()
            .oneshot(get(Some("Bearer vk_user")))
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        app.clone()
            .oneshot(get(Some("Bearer vk_admin")))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    let resp = app
        .oneshot(get(Some("Bearer metrics-token-123")))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let prom = read_body_text(resp).await;
    assert!(prom.contains(r#"model="other""#), "{prom}");
    assert!(!prom.contains("attacker-"), "{prom}");
}

#[tokio::test]
async fn live_model_listing_is_rate_limited() {
    let discovery = Arc::new(CountingDiscovery(AtomicUsize::new(0)));
    let client = Client::builder()
        .with_discovery_ttl(Duration::ZERO)
        .register_endpoint(EndpointEntry::custom("disc", "disc").with_discovery(discovery.clone()))
        .build();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::default(),
        mem_ledger(),
    ));
    let app = build_router(state);
    let get = || {
        Request::builder()
            .uri("/v1/models?live=true")
            .body(Body::empty())
            .unwrap()
    };
    let mut tasks = Vec::new();
    for _ in 0..5 {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            app.oneshot(get()).await.unwrap().status()
        }));
    }
    for t in tasks {
        assert_eq!(t.await.unwrap(), StatusCode::OK);
    }
    assert_eq!(discovery.0.load(Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------------------------------------
// 9. Trace context, 10. registry, 14. anthropic-beta
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn passthrough_forwards_traceparent_and_betas_as_sent_and_refuses_unlisted_unpriced_ones() {
    let raw = Arc::new(ScriptedRaw::new(anthropic_ok_unary, no_stream));
    let client = Client::builder()
        .register_endpoint(raw_endpoint(
            "ant",
            WireProtocol::AnthropicMessages,
            raw.clone(),
        ))
        .build();
    let mut state = GatewayState::new(client, VirtualKeyStore::default(), mem_ledger());
    state.anthropic_beta_allowlist = vec!["code-execution-2025-08-25".into()];
    let app = build_router(Arc::new(state));
    let parent_trace = "4bf92f3577b34da6a3ce929d0e0e4736";
    let resp = app.clone()
        .oneshot(post_with(
            "/v1/messages",
            &[
                ("x-connectllm-endpoint", "ant"),
                (
                    "anthropic-beta",
                    "interleaved-thinking-2025-05-14, fast-mode-2026-02-01,future-beta-2099-01-01",
                ),
                ("traceparent", &format!("00-{parent_trace}-00f067aa0ba902b7-01")),
            ],
            r#"{"model":"claude-sonnet-4-6","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let (headers, traceparent) = {
        let seen = raw.seen.lock().unwrap();
        (seen.headers[0].clone(), seen.traceparents[0].clone())
    };
    let get = |name: &str| {
        headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(
        get("anthropic-beta").as_deref(),
        Some("interleaved-thinking-2025-05-14, fast-mode-2026-02-01,future-beta-2099-01-01")
    );
    // The client's own traceparent is not copied; the context carries the gateway's.
    assert_eq!(get("traceparent"), None);
    let tp = traceparent.unwrap();
    assert!(tp.starts_with(&format!("00-{parent_trace}-")), "{tp}");
    assert!(
        !tp.contains("00f067aa0ba902b7"),
        "upstream must see the gateway span as parent: {tp}"
    );

    // A beta the ledger cannot price is forwarded when the operator listed it, and refused and
    // named when not, never dropped from the header while the body keeps what it unlocks.
    let send = |app: axum::Router, beta: &'static str| async move {
        app.oneshot(post_with(
            "/v1/messages",
            &[("x-connectllm-endpoint", "ant"), ("anthropic-beta", beta)],
            r#"{"model":"claude-sonnet-4-6","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap()
    };
    let resp = send(app.clone(), "code-execution-2025-08-25").await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(raw.seen.lock().unwrap().paths.len(), 2);
    let resp = send(app, "context-1m-2025-08-07, skills-2025-10-02").await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let error = read_body_json(resp).await;
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("skills-2025-10-02"),
        "{error}"
    );
    assert_eq!(raw.seen.lock().unwrap().paths.len(), 2);
}

/// Fast mode is priced, not refused: with an empty allowlist its beta is forwarded, and the
/// speed the response reports in `usage.speed` prices the call at the fast rate.
#[tokio::test]
async fn fast_mode_beta_is_forwarded_and_billed_at_the_fast_rate() {
    let raw = Arc::new(ScriptedRaw::new(
        |body| {
            // Anthropic reports the speed that served the call in `usage.speed`.
            let speed = body.get("speed").cloned().unwrap_or(json!("standard"));
            let out = json!({
                "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 1000, "output_tokens": 500, "speed": speed}
            });
            (200, Bytes::from(serde_json::to_vec(&out).unwrap()))
        },
        no_stream,
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint(
            "ant",
            WireProtocol::AnthropicMessages,
            raw.clone(),
        ))
        .build();
    let mut state = GatewayState::new(client, VirtualKeyStore::default(), mem_ledger());
    // $1 per million tokens each way; fast mode costs six times as much.
    state.fallback_pricing =
        Some(ModelPricing::new(1_000_000, 1_000_000).with_multiplier("speed:fast", 6_000));
    let state = Arc::new(state);
    for speed in [None, Some("fast")] {
        let mut body = json!({"model": "unlisted-claude", "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}]});
        if let Some(speed) = speed {
            body["speed"] = json!(speed);
        }
        let before = state.ledger.summary_by_key().await.unwrap();
        let before = before.first().map_or(0, |s| s.spent_microdollars);
        let resp = build_router(state.clone())
            .oneshot(post_with(
                "/v1/messages",
                &[
                    ("x-connectllm-endpoint", "ant"),
                    ("anthropic-beta", "fast-mode-2026-02-01"),
                ],
                body.to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{speed:?}");
        let after = state.ledger.summary_by_key().await.unwrap()[0].spent_microdollars;
        // The first call costs 1,500; the fast one 6 x 1,500 = 9,000.
        assert_eq!(after - before, if speed.is_some() { 9_000 } else { 1_500 },);
        let seen = raw.seen.lock().unwrap();
        let sent = seen
            .headers
            .last()
            .unwrap()
            .iter()
            .find(|(k, _)| k == "anthropic-beta")
            .map(|(_, v)| v.clone());
        assert_eq!(sent.as_deref(), Some("fast-mode-2026-02-01"));
    }
}

/// With an empty allowlist, a request with `context_management` reaches the Anthropic upstream with
/// its body and its `anthropic-beta` header as sent, and the response's `context_management`
/// comes back to the caller, unary and streamed.
#[tokio::test]
async fn context_management_and_its_betas_pass_through_as_sent() {
    let applied = json!({"applied_edits": [
        {"type": "clear_tool_uses_20250919", "cleared_tool_uses": 3, "cleared_input_tokens": 1200},
        {"type": "clear_thinking_20251015", "cleared_thinking_turns": 2, "cleared_input_tokens": 800}
    ]});
    let unary_applied = applied.clone();
    let raw = Arc::new(ScriptedRaw::new(
        move |body| {
            let mut out = json!({
                "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 6}
            });
            out["context_management"] = unary_applied.clone();
            (200, Bytes::from(serde_json::to_vec(&out).unwrap()))
        },
        |_| {
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-5-5\",\"content\":[],\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":6},\"context_management\":{\"applied_edits\":[{\"type\":\"clear_tool_uses_20250919\",\"cleared_tool_uses\":3,\"cleared_input_tokens\":1200}]}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            ]
        },
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint(
            "ant",
            WireProtocol::AnthropicMessages,
            raw.clone(),
        ))
        .build();
    let app = build_router(Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::default(),
        mem_ledger(),
    )));
    let betas = "context-management-2025-06-27, compact-2026-01-12,fast-mode-2026-02-01";
    let context_management = json!({"edits": [
        {"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 30000},
         "keep": {"type": "tool_uses", "value": 3}, "clear_at_least": {"type": "input_tokens", "value": 5000}},
        {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 1}},
        {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 150000}},
        {"type": "future_edit_20991231", "option": true}
    ]});
    for stream in [false, true] {
        let body = json!({"model": "claude-sonnet-5-5", "max_tokens": 100, "stream": stream,
            "context_management": context_management,
            "messages": [{"role": "user", "content": "hi"}]});
        let resp = app
            .clone()
            .oneshot(post_with(
                "/v1/messages",
                &[("x-connectllm-endpoint", "ant"), ("anthropic-beta", betas)],
                body.to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "stream={stream}");
        assert_eq!(resp.headers()["x-connectllm-passthrough"], "true");
        let text = read_body_text(resp).await;
        if stream {
            assert!(text.contains("\"cleared_tool_uses\":3"), "{text}");
            assert!(text.contains("\"context_management\""), "{text}");
        } else {
            let out: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(out["context_management"], applied);
        }
        let seen = raw.seen.lock().unwrap();
        let sent_body = seen.bodies.last().unwrap();
        assert_eq!(sent_body["context_management"], context_management);
        let header = seen
            .headers
            .last()
            .unwrap()
            .iter()
            .find(|(k, _)| k == "anthropic-beta")
            .map(|(_, v)| v.as_str());
        assert_eq!(header, Some(betas), "stream={stream}");
    }
}

#[test]
fn registry_keeps_a_custom_factorys_flags_unless_the_config_sets_them() {
    struct ZdrFactory;
    impl connectllm_gateway::EndpointFactory for ZdrFactory {
        fn build(
            &self,
            ep: &EndpointConfig,
            builder: connectllm_engine::ClientBuilder,
        ) -> Result<connectllm_engine::ClientBuilder, LlmError> {
            Ok(builder
                .register_endpoint(EndpointEntry::custom(&ep.id, "zdr_custom").with_zdr(true)))
        }
    }
    let mut registry = ProviderRegistry::new();
    registry.register("zdr_custom", Arc::new(ZdrFactory));
    let endpoint = |id: &str, zdr| {
        let mut endpoint = EndpointConfig::default();
        endpoint.id = id.into();
        endpoint.protocol = "zdr_custom".into();
        endpoint.zdr = zdr;
        endpoint
    };
    let client = registry
        .apply_endpoints(
            &[endpoint("kept", None), endpoint("overridden", Some(false))],
            Client::builder(),
        )
        .unwrap()
        .build();
    assert!(client.endpoints()["kept"].zdr);
    assert!(!client.endpoints()["overridden"].zdr);
}

#[test]
fn registry_respects_explicit_zdr_false_for_bedrock_and_vertex() {
    let endpoints = vec![
        {
            let mut endpoint = EndpointConfig::default();
            endpoint.id = "bedrock".into();
            endpoint.protocol = "bedrock_converse".into();
            endpoint.region = Some("us-east-1".into());
            endpoint.zdr = Some(false);
            endpoint
        },
        {
            let mut endpoint = EndpointConfig::default();
            endpoint.id = "bedrock-default".into();
            endpoint.protocol = "bedrock_converse".into();
            endpoint.region = Some("us-east-1".into());
            endpoint
        },
        {
            let mut endpoint = EndpointConfig::default();
            endpoint.id = "vertex".into();
            endpoint.protocol = "vertex_generate".into();
            endpoint.project = Some("p".into());
            endpoint.zdr = Some(false);
            endpoint
        },
    ];
    let builder = Client::builder().with_transport_config({
        let mut config = connectllm_engine::transport::TransportConfig::default();
        config.connect_timeout = Duration::from_secs(3);
        config
    });
    let client = ProviderRegistry::with_builtins()
        .apply_endpoints(&endpoints, builder)
        .unwrap()
        .build();
    assert!(!client.endpoints()["bedrock"].zdr);
    assert!(!client.endpoints()["bedrock-default"].zdr);
    assert!(!client.endpoints()["vertex"].zdr);
}

#[test]
fn registry_builds_bedrock_invoke_with_the_same_options_as_converse() {
    let mut invoke = EndpointConfig::default();
    invoke.id = "claude".into();
    invoke.protocol = "bedrock_invoke".into();
    invoke.region = Some("eu-west-1".into());
    invoke.role_arn = Some("arn:aws:iam::123456789012:role/batch".into());
    let config = |protocol: &str| -> connectllm_gateway::GatewayConfig {
        serde_json::from_value(json!({"endpoints": [{
            "id": "ep", "protocol": protocol, "region": "eu-west-1"}]}))
        .unwrap()
    };
    assert!(config("bedrock_invoke").validate().is_ok());
    assert!(config("bedrock_converse").validate().is_ok());
    // AWS options still belong to Bedrock alone.
    assert!(config("openai_chat").validate().is_err());
    let mut converse = invoke.clone();
    converse.id = "converse".into();
    converse.protocol = "bedrock_converse".into();

    let builder = Client::builder();
    let client = ProviderRegistry::with_builtins()
        .apply_endpoints(&[invoke, converse], builder)
        .unwrap()
        .build();
    assert_eq!(
        client.endpoints()["claude"].protocol,
        WireProtocol::BedrockInvoke
    );
    assert_eq!(
        client.endpoints()["converse"].protocol,
        WireProtocol::BedrockConverse
    );
    // Same endpoint otherwise: embeddings, discovery and pass-through are there too.
    let entry = &client.endpoints()["claude"];
    assert!(entry.chat.is_some() && entry.embeddings.is_some() && entry.discovery.is_some());
    assert!(entry.raw.is_some());
}

#[tokio::test]
async fn pii_in_fields_the_parser_drops_still_pins_passthrough() {
    let raw = Arc::new(ScriptedRaw::new(anthropic_ok_unary, no_stream));
    let mut ep = raw_endpoint("ant", WireProtocol::AnthropicMessages, raw.clone());
    ep.zdr = false;
    let client = Client::builder().register_endpoint(ep).build();
    let mut state = GatewayState::new(client, VirtualKeyStore::default(), mem_ledger());
    state.pii_policy = PiiPolicy::Block;
    let app = build_router(Arc::new(state));
    let resp = app
        .oneshot(post_with(
            "/v1/messages",
            &[("x-connectllm-endpoint", "ant")],
            r#"{"model":"claude-sonnet-4-6","max_tokens":10,"metadata":{"note":"ssn 123-45-6789"},"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    assert!(raw.seen.lock().unwrap().paths.is_empty());
}

#[test]
fn otlp_exporter_outside_a_runtime_is_an_error_not_a_silent_no_op() {
    let err = connectllm_gateway::OtlpExporter::new(
        "http://127.0.0.1:4318/v1/traces",
        Vec::new(),
        connectllm_engine::transport::TransportConfig::default(),
    )
    .err()
    .expect("no runtime must be reported");
    assert!(err.contains("Tokio runtime"), "{err}");
}

#[tokio::test]
async fn audit_first_error_preserves_lifetime_spend() {
    let raw = Arc::new(ScriptedRaw::new(anthropic_ok_unary, no_stream));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ep", WireProtocol::AnthropicMessages, raw))
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "test");
    key.max_budget_microdollars = Some(1000);
    let state = keyed_state(client, vec![key]);
    state.ledger.record(entry(1, "tenant", 1000)).await.unwrap();
    let app = build_router(Arc::new(state));
    for (model, expected) in [("unpriced-fixture", 403), ("claude-sonnet-4-6", 429)] {
        let body =
            json!({"model":model,"max_tokens":10,"messages":[{"role":"user","content":"hi"}]});
        let res = app
            .clone()
            .oneshot(post_with(
                "/v1/messages",
                &[("x-api-key", "test")],
                body.to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(res.status().as_u16(), expected, "{model}");
    }
}

#[tokio::test]
async fn audit_embedding_respects_local_suffix() {
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("gem", "mock").with_embeddings(Arc::new(FixedEmbed)),
        )
        .build();
    let app = build_router(Arc::new(keyed_state(client, vec![])));
    let res = app
        .oneshot(post_json(
            "/v1/embeddings",
            r#"{"model":"m:local","input":"hi"}"#,
        ))
        .await
        .unwrap();
    assert!(res.status().is_client_error(), "{}", res.status());
}

#[tokio::test]
async fn audit_ledger_rejects_or_verifies_boundary_values() {
    let ledger = mem_ledger();
    if ledger.record(entry(1, "tenant", u64::MAX)).await.is_ok() {
        ledger.verify(VerifyMode::Full).await.unwrap();
    }
}

#[test]
fn audit_remote_vllm_requires_explicit_local_trust() {
    let mut ep = EndpointConfig::default();
    ep.id = "remote".into();
    ep.protocol = "vllm_native".into();
    ep.base_url = "https://inference.example.com".into();
    ep.zdr = Some(false);
    let client = ProviderRegistry::with_builtins()
        .apply_endpoints(&[ep], Client::builder())
        .unwrap()
        .build();
    let entry = &client.endpoints()["remote"];
    assert!(
        !entry.local && !entry.zdr,
        "local={}, zdr={}",
        entry.local,
        entry.zdr
    );
}

#[tokio::test]
async fn audit_unrecognized_endpoint_is_not_a_metric_label() {
    let state = Arc::new(keyed_state(Client::builder().build(), vec![]));
    let app = build_router(state.clone());
    let res = app
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-connectllm-endpoint", "unused-fixture")],
            r#"{"model":"m","messages":[]}"#,
        ))
        .await
        .unwrap();
    assert!(res.status().is_client_error());
    assert!(!state.metrics.render_prometheus().contains("unused-fixture"));
}

#[tokio::test]
async fn audit_chat_passthrough_eof_is_not_success() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| (200, Bytes::new()),
        |_| vec!["data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"],
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ep", WireProtocol::OpenAiChat, raw))
        .build();
    let state = Arc::new(keyed_state(client, vec![]));
    let res = build_router(state.clone())
        .oneshot(post_json(
            "/v1/chat/completions",
            r#"{"model":"gpt-5.4-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert!(res.headers().contains_key("x-connectllm-passthrough"));
    let _body = read_body_text(res).await;
    let metrics = state.metrics.render_prometheus();
    assert!(metrics.contains("status=\"502\""), "{metrics}");
}

#[tokio::test]
async fn audit_gemini_adapter_without_usage_keeps_nonzero_estimate() {
    use connectllm_engine::auth::NoAuthSigner;
    let upstream = axum::Router::new()
        .fallback(|| async { axum::Json(json!({"embedding":{"values":[0.2,0.4]}})) });
    let addr = common::spawn_upstream(upstream).await;
    let client = Client::builder()
        .with_gemini(
            "gem",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
    key.max_budget_microdollars = Some(1000);
    let mut state = keyed_state(client, vec![key]);
    let mut rates = ModelPricing::default();
    rates.input_micros_per_1m = 1_000_000;
    state.fallback_pricing = Some(rates);
    let state = Arc::new(state);
    let res = build_router(state.clone())
        .oneshot(post_with(
            "/v1beta/models/text-embedding-004:embedContent",
            &[("x-api-key", "fixture")],
            r#"{"content":{"parts":[{"text":"abcdefgh"}]}}"#,
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(state.ledger.key_spent_microdollars("tenant").await.unwrap() > 0);
}

#[tokio::test]
async fn diligence_native_stream_with_partial_usage() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| (200, Bytes::new()),
        |_| {
            vec![
                "data: {\"choices\":[{\"delta\":{\"content\":\"hello world\"}}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4}}\n\n",
                "data: [DONE]\n\n",
            ]
        },
    ));
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ep", WireProtocol::OpenAiChat, raw))
        .build();
    let state = Arc::new(keyed_state(client, vec![]));
    let resp = build_router(state.clone())
        .oneshot(post_json(
            "/v1/chat/completions",
            r#"{"model":"gpt-5.4-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(read_body_text(resp).await.contains("hello world"));
    let spent = state.ledger.summary_by_key().await.unwrap()[0].spent_microdollars;
    assert!(spent > 3, "only prompt billed {spent}");
}

#[tokio::test]
async fn diligence_billable_gateway_with_catalog_local_model() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| {
            (
                200,
                Bytes::from_static(
                    br#"{"model":"qwen3:8b","usage":{"prompt_tokens":10,"completion_tokens":10}}"#,
                ),
            )
        },
        no_stream,
    ));
    let client = Client::builder()
        .register_endpoint(
            raw_endpoint("paid", WireProtocol::OpenAiChat, raw.clone()).with_billing(true),
        )
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
    key.max_budget_microdollars = Some(1);
    let mut state = keyed_state(client, vec![key]);
    let mut rates = ModelPricing::default();
    rates.input_micros_per_1m = 1_000_000;
    rates.output_micros_per_1m = 1_000_000;
    state.fallback_pricing = Some(rates);
    let state = Arc::new(state);
    let res = build_router(state.clone())
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-api-key", "fixture")],
            r#"{"model":"qwen3:8b","messages":[{"role":"user","content":"hello"}]}"#,
        ))
        .await
        .unwrap();
    let spend = state.ledger.key_spent_microdollars("tenant").await.unwrap();
    assert_eq!(
        res.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "spend={spend}, calls={}",
        raw.seen.lock().unwrap().paths.len()
    );
}

#[tokio::test]
async fn diligence_malformed_embedding_preserves_reported_spend() {
    use connectllm_engine::auth::NoAuthSigner;
    let upstream = axum::Router::new().fallback(|| async {
        axum::Json(json!({
            "model":"text-embedding-3-large","data":[{"index":0,"embedding":[]}],
            "usage":{"prompt_tokens":100, "total_tokens":100}
        }))
    });
    let addr = common::spawn_upstream(upstream).await;
    let client = Client::builder()
        .with_openai_chat(
            "ep",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
    key.max_budget_microdollars = Some(1000);
    let state = Arc::new(keyed_state(client, vec![key]));
    let res = build_router(state.clone())
        .oneshot(post_with(
            "/v1/embeddings",
            &[("x-api-key", "fixture")],
            r#"{"model":"text-embedding-3-large","input":"abcdefgh"}"#,
        ))
        .await
        .unwrap();
    assert!(res.status().is_server_error(), "{:?}", res.status());
    let spend = state.ledger.key_spent_microdollars("tenant").await.unwrap();
    let holds = state.ledger.pending_spend().await.unwrap();
    assert_eq!(spend, 13);
    assert!(holds.is_empty());
}

#[tokio::test]
async fn paid_imported_model_uses_fallback_for_native_and_translated_chat() {
    use connectllm_engine::{auth::NoAuthSigner, catalog::Catalog};
    let upstream = axum::Router::new().fallback(|axum::Json(body):axum::Json<serde_json::Value>| async move {
        if body["stream"]==true {
            ([( "content-type","text/event-stream")],concat!(
                "data: {\"model\":\"fixture\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
                "data: [DONE]\n\n"
            ).to_string())
        }else{
            ([("content-type","application/json")],json!({"model":"fixture","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":3,"completion_tokens":2}}).to_string())
        }
    });
    let addr = common::spawn_upstream(upstream).await;
    let mut catalog = Catalog::builtin();
    let mut instance = connectllm_core::LocalModelInstance::default();
    instance.id = "fixture".into();
    catalog.overlay_live_models("local", &[instance]);
    assert!(catalog.billable_price("fixture").is_none());
    for native in [true, false] {
        let client = Client::builder()
            .with_catalog(Arc::new(catalog.clone()))
            .with_openai_chat(
                "paid",
                format!("http://{addr}"),
                Arc::new(NoAuthSigner::localhost()),
            )
            .unwrap()
            .set_endpoint_billing("paid", Some(true))
            .unwrap()
            .build();
        let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
        key.max_budget_microdollars = Some(1000);
        let mut state = keyed_state(client, vec![key]);
        state.enable_passthrough = native;
        let mut rate = ModelPricing::default();
        rate.input_micros_per_1m = 1_000_000;
        rate.output_micros_per_1m = 2_000_000;
        state.fallback_pricing = Some(rate);
        let state = Arc::new(state);
        for stream in [false, true] {
            let req = json!({"model":"fixture","messages":[{"role":"user","content":"hi"}],"stream":stream,"max_tokens":8});
            let res = build_router(state.clone())
                .oneshot(post_with(
                    "/v1/chat/completions",
                    &[("x-api-key", "fixture"), ("x-connectllm-endpoint", "paid")],
                    req.to_string(),
                ))
                .await
                .unwrap();
            if res.status() != StatusCode::OK {
                panic!(
                    "native {native} stream {stream} failed {}",
                    read_body_text(res).await
                );
            }
            assert_eq!(
                res.headers().contains_key("x-connectllm-passthrough"),
                native
            );
            assert!(read_body_text(res).await.contains("ok"));
            assert_eq!(
                state.ledger.key_spent_microdollars("tenant").await.unwrap(),
                if stream { 14 } else { 7 }
            );
        }
    }
}

/// Engine-path chat model whose upstream rejects the gateway's own credentials.
struct ExpiredUpstream;

impl ChatModel for ExpiredUpstream {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some(ModelCapabilities::default())
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async { Err(LlmError::auth_expired("upstream key revoked")) })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::auth_expired("upstream key revoked")) })
    }
}

#[tokio::test]
async fn error_bodies_use_each_dialects_sdk_shape() {
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("expired", "expired")
                .with_chat(Arc::new(ExpiredUpstream))
                .with_zdr(true),
        )
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.max_budget_microdollars = Some(0);
    let free = VirtualKeyConfig::from_plaintext("free", "vk_free");
    let app = build_router(Arc::new(keyed_state(client, vec![key, free])));
    let call = |uri: &'static str, key: &'static str, body: &'static str| {
        let app = app.clone();
        async move {
            let resp = app
                .oneshot(post_with(
                    uri,
                    &[("x-api-key", key), ("x-connectllm-endpoint", "expired")],
                    body,
                ))
                .await
                .unwrap();
            let status = resp.status();
            let headers = resp.headers().clone();
            let body: Value = serde_json::from_str(&read_body_text(resp).await).unwrap();
            (status, headers, body)
        }
    };
    let chat = r#"{"model":"claude-sonnet-4-6","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#;
    let gemini = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;

    // Unknown key, per dialect.
    let (status, _, body) = call("/v1/chat/completions", "nope", chat).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["code"], "invalid_api_key");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["param"].is_null());
    let (status, _, body) = call("/v1/messages", "nope", chat).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "authentication_error");
    let (status, _, body) = call(
        "/v1beta/models/gemini-2.5-pro:generateContent",
        "nope",
        gemini,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["code"], 401);
    assert_eq!(body["error"]["status"], "UNAUTHENTICATED");

    // Budget exhaustion is a 429 that SDKs are told not to retry.
    let (status, headers, body) = call("/v1/messages", "vk_tenant", chat).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(headers["x-should-retry"], "false");
    assert!(!headers.contains_key("retry-after"));
    assert_eq!(body["error"]["type"], "rate_limit_error");
    let (_, _, body) = call("/v1/chat/completions", "vk_tenant", chat).await;
    assert_eq!(body["error"]["type"], "insufficient_quota");

    // The upstream rejecting the gateway's credentials is a bad gateway, not the caller's 401.
    let (status, headers, body) = call("/v1/messages", "vk_free", chat).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(headers["x-should-retry"], "false");
    assert_eq!(body["error"]["type"], "api_error");
    let (status, _, body) = call(
        "/v1beta/models/claude-sonnet-4-6:generateContent",
        "vk_free",
        gemini,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(body["error"]["status"], "UNAVAILABLE");
}

#[tokio::test]
async fn one_process_writes_a_ledger_and_others_can_only_read_it() {
    let dir = temp_dir("ledger_lock");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("audit.db");
    let key = LedgerKey::generate().unwrap();
    let ledger = AuditLedger::open(&path, key.clone()).unwrap();
    // Ledgers opened again in this process share the lock.
    let again = AuditLedger::open(&path, key.clone()).unwrap();
    drop(again);

    // Simulate another process: a second handle on the lock file.
    drop(ledger);
    let other = std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join("audit.db.lock"))
        .unwrap();
    // The writer thread releases the lock after its last queued write.
    for _ in 0..200 {
        if other.try_lock().is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let err = AuditLedger::open(&path, key.clone()).err().unwrap();
    assert!(matches!(err, LedgerError::Locked(_)), "{err}");
    assert!(err.to_string().contains("one gateway per ledger"), "{err}");
    // Read-only inspection works while the writer holds the lock.
    let reader = AuditLedger::open_read_only(&path, key.clone()).unwrap();
    assert_eq!(
        reader.verify(VerifyMode::Full).await.unwrap().event_count,
        0
    );
    assert!(reader.pending_spend().await.unwrap().is_empty());
    other.unlock().unwrap();
    drop(other);
    AuditLedger::open(&path, key).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

/// Writes a raw HTTP/1.1 POST and returns the connection.
async fn raw_post(
    addr: std::net::SocketAddr,
    uri: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> tokio::net::TcpStream {
    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    let mut req = format!(
        "POST {uri} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(body);
    conn.write_all(req.as_bytes()).await.unwrap();
    conn
}

#[tokio::test]
async fn shutdown_cancels_and_settles_a_stream_still_in_flight() {
    let raw = Arc::new({
        let mut r = ScriptedRaw::new(anthropic_ok_unary, |_| {
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":1}}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"0123456789012345678901234567890123456789\"}}\n\n",
            ]
        });
        r.hang_after_stream = true;
        r
    });
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ant", WireProtocol::AnthropicMessages, raw))
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.max_budget_microdollars = Some(10_000_000);
    let mut state = keyed_state(client, vec![key]);
    state.limits.shutdown_drain = Duration::from_millis(200);
    let state = Arc::new(state);
    let ledger = state.ledger.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_listener(listener, state.clone(), async {
        let _ = stop_rx.await;
    }));

    let mut conn = raw_post(
        addr,
        "/v1/messages",
        &[("x-api-key", "vk_tenant"), ("x-connectllm-endpoint", "ant")],
        r#"{"model":"claude-sonnet-4-6","max_tokens":1000,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    let mut seen = Vec::new();
    let mut buf = [0u8; 4096];
    while !String::from_utf8_lossy(&seen).contains("0123456789") {
        let n = conn.read(&mut buf).await.unwrap();
        assert!(n > 0, "stream closed early");
        seen.extend_from_slice(&buf[..n]);
    }
    // The hold for the full estimate is durable while the stream runs.
    assert_eq!(ledger.pending_spend().await.unwrap().len(), 1);

    stop_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), conn.read_to_end(&mut seen))
        .await
        .expect("the cancelled stream never ended")
        .unwrap();
    let text = String::from_utf8_lossy(&seen);
    assert!(text.contains("event: error"), "{text}");
    assert!(text.contains("overloaded_error"), "{text}");
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("shutdown hung")
        .unwrap()
        .unwrap();

    // Settled at the usage seen (1000 input at $3/M plus ~10 output at $15/M), hold retired.
    assert_eq!(ledger.event_count().await.unwrap(), 1);
    assert!(ledger.pending_spend().await.unwrap().is_empty());
    assert_eq!(
        ledger.key_spent_microdollars("tenant").await.unwrap(),
        3_150
    );
    ledger.verify(VerifyMode::Full).await.unwrap();
    assert!(
        state
            .metrics
            .render_prometheus()
            .contains(r#"status="503""#)
    );
}

#[tokio::test]
async fn per_key_concurrency_is_capped_until_the_stream_ends() {
    let raw = Arc::new({
        let mut r = ScriptedRaw::new(anthropic_ok_unary, |_| {
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
            ]
        });
        r.hang_after_stream = true;
        r
    });
    let client = Client::builder()
        .register_endpoint(raw_endpoint("ant", WireProtocol::AnthropicMessages, raw))
        .build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.max_concurrent = Some(1);
    let other = VirtualKeyConfig::from_plaintext("other", "vk_other");
    let state = Arc::new(keyed_state(client, vec![key, other]));
    let app = build_router(state.clone());
    let call = |key: &'static str, stream: bool| {
        let app = app.clone();
        let body = if stream {
            r#"{"model":"claude-sonnet-4-6","max_tokens":5,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#
        } else {
            r#"{"model":"claude-sonnet-4-6","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}"#
        };
        async move {
            app.oneshot(post_with(
                "/v1/messages",
                &[("x-api-key", key), ("x-connectllm-endpoint", "ant")],
                body,
            ))
            .await
            .unwrap()
        }
    };
    let held = call("vk_tenant", true).await;
    assert_eq!(held.status(), StatusCode::OK);
    let refused = call("vk_tenant", false).await;
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(refused.headers()["retry-after"], "1");
    assert!(read_body_text(refused).await.contains("max_concurrent"));
    // Other keys are unaffected.
    assert_eq!(call("vk_other", false).await.status(), StatusCode::OK);
    drop(held);
    wait_for_events(&state.ledger, 2).await;
    assert_eq!(call("vk_tenant", false).await.status(), StatusCode::OK);
}

/// A pass-through upstream that streams large OpenAI Chat chunks forever.
struct Firehose;

impl RawTransport for Firehose {
    fn send_raw<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        Box::pin(async { Err(LlmError::unsupported("unary", "firehose", "")) })
    }

    fn send_raw_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        let frame = Bytes::from(format!(
            "data: {}\n\n",
            json!({"model":"gpt-5.4-mini","choices":[{"index":0,"delta":{"content":"x".repeat(32 * 1024)}}]})
        ));
        Box::pin(async move {
            let stream: BoxStream<'static, Result<Bytes, LlmError>> = Box::pin(
                futures_util::stream::repeat_with(move || Ok(frame.clone())).then(|chunk| async {
                    tokio::task::yield_now().await;
                    chunk
                }),
            );
            Ok(RawHttpStreamResponse {
                status: 200,
                headers: vec![],
                stream,
            })
        })
    }
}

/// A pass-through upstream that answers every request with a 429 and a retry hint.
struct RateLimited;

impl RateLimited {
    const BODY: &'static str =
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
    const HEADERS: [(&'static str, &'static str); 3] = [
        ("content-type", "application/json"),
        ("retry-after", "9"),
        ("request-id", "req_upstream_1"),
    ];
}

impl RawTransport for RateLimited {
    fn send_raw<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        Box::pin(async {
            Ok(RawHttpResponse {
                status: 429,
                headers: Self::HEADERS
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
                body: Bytes::from(Self::BODY),
            })
        })
    }

    fn send_raw_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        Box::pin(async {
            let stream: BoxStream<'static, Result<Bytes, LlmError>> = Box::pin(
                futures_util::stream::iter(vec![Ok(Bytes::from(Self::BODY))]),
            );
            Ok(RawHttpStreamResponse {
                status: 429,
                headers: Self::HEADERS
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
                stream,
            })
        })
    }
}

/// A pass-through client gets the upstream's error status, retry hint, request id, content
/// type and body unchanged, on both the unary and the streaming route.
#[tokio::test]
async fn passthrough_relays_an_upstream_error_with_its_headers_and_body() {
    let mut ep = EndpointEntry::new("ant", WireProtocol::AnthropicMessages);
    ep.raw = Some(Arc::new(RateLimited));
    ep.zdr = true;
    let client = Client::builder().register_endpoint(ep).build();
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("tenant", "vk_tenant")],
    ));
    let app = build_router(state);
    for stream in [false, true] {
        let body = format!(
            r#"{{"model":"claude-sonnet-4-6","max_tokens":5,"stream":{stream},"messages":[{{"role":"user","content":"hi"}}]}}"#
        );
        let resp = app
            .clone()
            .oneshot(post_with(
                "/v1/messages",
                &[("x-api-key", "vk_tenant"), ("x-connectllm-endpoint", "ant")],
                body,
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "stream={stream}"
        );
        assert_eq!(resp.headers()["retry-after"], "9");
        assert_eq!(resp.headers()["request-id"], "req_upstream_1");
        assert_eq!(resp.headers()["content-type"], "application/json");
        assert_eq!(resp.headers()["x-connectllm-passthrough"], "true");
        assert_eq!(read_body_text(resp).await, RateLimited::BODY);
    }
}

#[tokio::test]
async fn a_client_that_stops_reading_is_disconnected_and_billed_as_abandoned() {
    let mut ep = EndpointEntry::new("fire", WireProtocol::OpenAiChat);
    ep.raw = Some(Arc::new(Firehose));
    ep.zdr = true;
    let client = Client::builder().register_endpoint(ep).build();
    let mut state = keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("tenant", "vk_tenant")],
    );
    state.limits.response_write_timeout = Duration::from_millis(300);
    state.limits.max_concurrent_requests = 1;
    let state = Arc::new(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_listener(listener, state.clone(), async {
        let _ = stop_rx.await;
    }));

    let body =
        r#"{"model":"gpt-5.4-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let hdr = [
        ("x-api-key", "vk_tenant"),
        ("x-connectllm-endpoint", "fire"),
    ];
    // Never read: the socket buffers fill and the gateway's writes stall.
    let stalled = raw_post(addr, "/v1/chat/completions", &hdr, body).await;
    for _ in 0..500 {
        if state.ledger.event_count().await.unwrap() >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(state.ledger.event_count().await.unwrap(), 1);
    assert!(
        state
            .metrics
            .render_prometheus()
            .contains(r#"status="499""#)
    );
    // The only request slot was released: a new request is admitted.
    let mut probe = tokio::net::TcpStream::connect(addr).await.unwrap();
    probe
        .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: vk_tenant\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut resp = String::new();
    probe.read_to_string(&mut resp).await.unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    drop(stalled);

    let _ = stop_tx.send(());
    server.await.unwrap().unwrap();
}

// ---------------------------------------------------------------------------------------------
// Anthropic refusal fallbacks and context management
// ---------------------------------------------------------------------------------------------

/// The `anthropic-beta` header and body of each request an upstream received.
type Seen = Arc<Mutex<Vec<(Option<String>, Value)>>>;

/// The documented response when Claude Fable declines and Claude Opus 4.8 answers, unary or as
/// a stream with a fallback before any output.
fn fallback_upstream(seen: Seen) -> axum::Router {
    axum::Router::new().fallback(
        move |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<Value>| {
            let seen = seen.clone();
            async move {
                let beta = headers
                    .get("anthropic-beta")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let stream = body["stream"] == json!(true);
                seen.lock().unwrap().push((beta, body));
                let fallback = json!({"type":"fallback","from":{"model":"claude-fable-5-2"},
                    "to":{"model":"claude-opus-4-8"},
                    "trigger":{"type":"refusal","category":"cyber"}});
                let iterations = json!([
                    {"type":"message","model":"claude-fable-5-2","input_tokens":535,
                     "output_tokens":0},
                    {"type":"fallback_message","model":"claude-opus-4-8","input_tokens":412,
                     "output_tokens":264}]);
                if stream {
                    let events = [
                        json!({"type":"message_start","message":{"id":"msg_1","type":"message",
                            "role":"assistant","model":"claude-opus-4-8","content":[],
                            "usage":{"input_tokens":412,"output_tokens":1}}}),
                        json!({"type":"content_block_start","index":0,"content_block":fallback}),
                        json!({"type":"content_block_stop","index":0}),
                        json!({"type":"content_block_start","index":1,
                            "content_block":{"type":"text","text":""}}),
                        json!({"type":"content_block_delta","index":1,
                            "delta":{"type":"text_delta","text":"Hi!"}}),
                        json!({"type":"content_block_stop","index":1}),
                        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
                            "usage":{"output_tokens":264,"iterations":iterations}}),
                        json!({"type":"message_stop"}),
                    ];
                    let sse: String = events
                        .iter()
                        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
                        .collect();
                    axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                } else {
                    axum::response::Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"id":"msg_1","type":"message","role":"assistant",
                                "model":"claude-opus-4-8",
                                "content":[fallback,{"type":"text","text":"Hi!"}],
                                "stop_reason":"end_turn",
                                "usage":{"input_tokens":412,"output_tokens":264,
                                         "iterations":iterations}})
                            .to_string(),
                        ))
                        .unwrap()
                }
            }
        },
    )
}

#[tokio::test]
async fn anthropic_fallbacks_reach_the_upstream_and_bill_each_attempt_at_its_model() {
    use connectllm_engine::auth::NoAuthSigner;
    // Fable's declined attempt at $8 in; Opus 4.8's answer at $5 in and $25 out.
    let billed = 535 * 8 + 412 * 5 + 264 * 25;
    let mut charged = 0;
    for native in [true, false] {
        for stream in [false, true] {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let addr = common::spawn_upstream(fallback_upstream(seen.clone())).await;
            let client = Client::builder()
                .with_anthropic(
                    "ant",
                    format!("http://{addr}"),
                    Arc::new(NoAuthSigner::localhost()),
                )
                .unwrap()
                .build();
            let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
            key.max_budget_microdollars = Some(10_000_000);
            let mut state = keyed_state(client, vec![key]);
            state.enable_passthrough = native;
            state.anthropic_beta_allowlist = vec!["server-side-fallback-2026-07-01".into()];
            let state = Arc::new(state);
            let body = json!({"model":"claude-fable-5-2","max_tokens":100,"stream":stream,
                "messages":[{"role":"user","content":"hi"}],
                "fallbacks":[{"model":"claude-opus-4-8"}]});
            let res = build_router(state.clone())
                .oneshot(post_with(
                    "/v1/messages",
                    &[
                        ("x-api-key", "fixture"),
                        ("anthropic-beta", "server-side-fallback-2026-07-01"),
                    ],
                    body.to_string(),
                ))
                .await
                .unwrap();
            assert_eq!(
                res.status(),
                StatusCode::OK,
                "native={native} stream={stream}"
            );
            let text = read_body_text(res).await;
            assert!(text.contains("\"fallback\""), "{text}");
            if !stream {
                let message: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(message["model"], "claude-opus-4-8");
                assert_eq!(
                    message["usage"]["iterations"][1]["type"],
                    "fallback_message"
                );
            }
            let (beta, sent) = seen.lock().unwrap()[0].clone();
            assert_eq!(beta.as_deref(), Some("server-side-fallback-2026-07-01"));
            assert_eq!(sent["fallbacks"], json!([{"model":"claude-opus-4-8"}]));
            let spent = state.ledger.key_spent_microdollars("tenant").await.unwrap();
            assert_eq!(spent, billed, "native={native} stream={stream}");
            charged += spent;
        }
    }
    assert_eq!(charged, billed * 4);
}

/// A translated request (no pass-through) carries the client's `anthropic-beta` flags to an
/// Anthropic upstream, and the beta the ledger cannot price is refused unless listed.
#[tokio::test]
async fn translated_requests_forward_client_betas_and_refuse_unpriced_ones() {
    use connectllm_engine::auth::NoAuthSigner;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let addr = common::spawn_upstream(fallback_upstream(seen.clone())).await;
    let client = Client::builder()
        .with_anthropic(
            "ant",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let mut state = keyed_state(client, vec![]);
    state.enable_passthrough = false;
    state.anthropic_beta_allowlist = vec!["code-execution-2025-08-25".into()];
    let app = build_router(Arc::new(state));
    let send = |beta: &'static str| {
        let app = app.clone();
        async move {
            app.oneshot(post_with(
                "/v1/messages",
                &[("x-connectllm-endpoint", "ant"), ("anthropic-beta", beta)],
                r#"{"model":"claude-opus-4-8","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .await
            .unwrap()
        }
    };
    // Forwarded, with the one the gateway would add itself sent once.
    let res = send("files-api-2025-04-14, code-execution-2025-08-25").await;
    assert_eq!(res.status(), StatusCode::OK);
    let (beta, _) = seen.lock().unwrap()[0].clone();
    assert_eq!(
        beta.as_deref(),
        Some("files-api-2025-04-14,code-execution-2025-08-25")
    );
    // Refused and named, and nothing is sent.
    let res = send("files-api-2025-04-14, skills-2025-10-02").await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let error = read_body_json(res).await;
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("skills-2025-10-02"),
        "{error}"
    );
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn anthropic_context_management_for_another_api_is_refused_in_the_anthropic_shape() {
    use connectllm_engine::auth::NoAuthSigner;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    // Model listings may be fetched; no chat request may be sent.
    let upstream = axum::Router::new().fallback(move |method: Method| {
        if method == Method::POST {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        async {
            axum::Json(json!({"object": "list", "data": [{"id": "gpt-5.4", "object": "model"}]}))
        }
    });
    let addr = common::spawn_upstream(upstream).await;
    let client = Client::builder()
        .with_openai_chat(
            "oai",
            format!("http://{addr}"),
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("tenant", "fixture")],
    ));
    for extra in [
        json!({"context_management":{"edits":[{"type":"clear_tool_uses_20250919"}]}}),
        json!({"compaction":{"type":"summarize"}}),
        json!({"fallbacks":"default"}),
    ] {
        let mut body = json!({"model":"gpt-5.4","max_tokens":100,
            "messages":[{"role":"user","content":"hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let res = build_router(state.clone())
            .oneshot(post_with(
                "/v1/messages",
                &[("x-api-key", "fixture")],
                body.to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_IMPLEMENTED, "{extra}");
        let error: Value = serde_json::from_str(&read_body_text(res).await).unwrap();
        assert_eq!(error["type"], "error", "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unsupported"),
            "{error}"
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// Native stream that sends `chunks` and then fails with a transport error, or just ends.
struct BrokenStream {
    chunks: Vec<&'static str>,
    fail: bool,
}

impl RawTransport for BrokenStream {
    fn send_raw<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        Box::pin(async { Err(LlmError::transient("unary not scripted")) })
    }

    fn send_raw_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        let mut chunks: Vec<Result<Bytes, LlmError>> = self
            .chunks
            .iter()
            .map(|c| Ok(Bytes::from_static(c.as_bytes())))
            .collect();
        if self.fail {
            chunks.push(Err(LlmError::transient("connection reset by peer")));
        }
        Box::pin(async move {
            Ok(RawHttpStreamResponse {
                status: 200,
                headers: vec![],
                stream: Box::pin(futures_util::stream::iter(chunks)),
            })
        })
    }
}

/// The `(event name, data)` of each SSE frame in `body`.
fn sse_frames(body: &str) -> Vec<(Option<String>, Value)> {
    body.split("\n\n")
        .filter(|f| !f.trim().is_empty())
        .map(|f| {
            let name = f
                .lines()
                .find_map(|l| l.strip_prefix("event: "))
                .map(str::to_string);
            let data = f.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
            (name, serde_json::from_str(data).unwrap_or(json!(data)))
        })
        .collect()
}

/// A pass-through stream cut off mid-way ends with the same terminal frames a translated stream
/// gets: for Responses an `error` event and `response.failed` that continue the upstream's
/// numbering and carry its response id and items; for the other APIs an `error` event in
/// their error shape.
#[tokio::test]
async fn passthrough_streams_cut_off_mid_way_end_in_the_dialects_error_frames() {
    const RESPONSES: &[&str] = &[
        "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_up\",\"object\":\"response\",\"created_at\":7,\"status\":\"in_progress\",\"model\":\"gpt-5.4-mini\",\"output\":[]}}\n\n",
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"id\":\"msg_up\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n",
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":2,\"item_id\":\"msg_up\",\"output_index\":0,\"content_index\":0,\"delta\":\"par\"}\n\n",
    ];
    let cases: [(&str, WireProtocol, &str, Vec<&'static str>); 4] = [
        (
            "/v1/responses",
            WireProtocol::OpenResponses,
            r#"{"model":"gpt-5.4-mini","stream":true,"input":"hi"}"#,
            RESPONSES.to_vec(),
        ),
        (
            "/v1/chat/completions",
            WireProtocol::OpenAiChat,
            r#"{"model":"gpt-5.4-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
            vec![
                "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"par\"}}]}\n\n",
            ],
        ),
        (
            "/v1/messages",
            WireProtocol::AnthropicMessages,
            r#"{"model":"claude-opus-4-8","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-4-8\",\"content\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
            ],
        ),
        (
            "/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse",
            WireProtocol::GeminiGenerate,
            r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            vec![
                "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"par\"}]}}]}\n\n",
            ],
        ),
    ];
    for (uri, protocol, body, chunks) in cases {
        for fail in [true, false] {
            let mut ep = EndpointEntry::new("ep", protocol);
            ep.raw = Some(Arc::new(BrokenStream {
                chunks: chunks.clone(),
                fail,
            }));
            ep.chat = Some(Arc::new(SlowChat {
                delay: Duration::ZERO,
                cost: 0,
                calls: AtomicUsize::new(0),
            }));
            let client = Client::builder().register_endpoint(ep).build();
            let state = Arc::new(keyed_state(client, vec![]));
            let res = build_router(state)
                .oneshot(post_json(uri, body.to_string()))
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK, "{uri}");
            assert!(
                res.headers().contains_key("x-connectllm-passthrough"),
                "{uri}"
            );
            let text = read_body_text(res).await;
            let frames = sse_frames(&text);
            let relayed = chunks.len();
            assert!(
                frames.len() > relayed,
                "{uri} fail={fail}: no error frame in {text}"
            );
            let (name, error) = &frames[relayed];
            assert_eq!(name.as_deref(), Some("error"), "{uri}: {text}");
            if protocol == WireProtocol::OpenResponses {
                assert_eq!(frames.len(), relayed + 2, "{text}");
                assert_eq!(error["type"], "error");
                assert_eq!(error["sequence_number"], 3);
                assert!(error["code"].is_string() && error["message"].is_string());
                let (name, failed) = &frames[relayed + 1];
                assert_eq!(name.as_deref(), Some("response.failed"));
                assert_eq!(failed["type"], "response.failed");
                assert_eq!(failed["sequence_number"], 4);
                let response = &failed["response"];
                assert_eq!(response["id"], "resp_up");
                assert_eq!(response["created_at"], 7);
                assert_eq!(response["model"], "gpt-5.4-mini");
                assert_eq!(response["status"], "failed");
                assert_eq!(response["output"][0]["id"], "msg_up");
                assert_eq!(response["error"]["code"], error["code"]);
            } else {
                assert_eq!(frames.len(), relayed + 1, "{text}");
                match protocol {
                    WireProtocol::AnthropicMessages => {
                        assert_eq!(error["type"], "error");
                        assert!(error["error"]["type"].is_string());
                    }
                    WireProtocol::GeminiGenerate => {
                        assert!(error["error"]["code"].is_number());
                        assert!(error["error"]["status"].is_string());
                    }
                    _ => assert!(error["error"]["message"].is_string()),
                }
            }
        }
    }
}

/// `background: true` is refused with a Responses-shaped 400 before any upstream call when the
/// route cannot pass it through natively: only the provider can run, fetch and cancel it.
#[tokio::test]
async fn background_responses_are_refused_where_they_cannot_pass_through() {
    for (with_raw, passthrough) in [(false, true), (true, false)] {
        let mut ep = EndpointEntry::new("ep", WireProtocol::OpenResponses);
        if with_raw {
            ep.raw = Some(Arc::new(BrokenStream {
                chunks: vec![],
                fail: true,
            }));
        }
        let chat = Arc::new(SlowChat {
            delay: Duration::ZERO,
            cost: 0,
            calls: AtomicUsize::new(0),
        });
        ep.chat = Some(chat.clone());
        let client = Client::builder().register_endpoint(ep).build();
        let mut state = keyed_state(client, vec![]);
        state.enable_passthrough = passthrough;
        let app = build_router(Arc::new(state));
        for stream in [false, true] {
            let body = json!({"model": "gpt-5.4-mini", "input": "hi", "background": true,
                              "stream": stream});
            let res = app
                .clone()
                .oneshot(post_json("/v1/responses", body.to_string()))
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::BAD_REQUEST);
            let error = read_body_json(res).await;
            assert_eq!(error["error"]["type"], "invalid_request_error", "{error}");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("`background`"),
                "{error}"
            );
        }
        assert_eq!(chat.calls.load(Ordering::SeqCst), 0);
    }
}

/// How a streamed background submission goes after `response.created`.
enum Submission {
    /// `response.in_progress`, then the stream closes before the response stops.
    Running,
    /// `response.completed` with the final usage.
    Completes,
    /// `response.completed` with the final usage once the sender fires.
    CompletesAfter(tokio::sync::oneshot::Receiver<()>),
    /// 400 characters of output text, then nothing more.
    WritesThenHangs,
}

/// A native OpenAI Responses upstream that keeps one background response.
struct BackgroundUpstream {
    calls: Mutex<Vec<(String, String)>>,
    /// The next streamed submission; `Running` when unset.
    submission: Mutex<Option<Submission>>,
}

impl BackgroundUpstream {
    const ID: &'static str = "resp_bg1";

    fn new() -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(Vec::new()),
            submission: Mutex::new(None),
        })
    }

    fn next_submission(&self, plan: Submission) {
        *self.submission.lock().unwrap() = Some(plan);
    }

    fn event(kind: &str, seq: u64, extra: Value) -> Bytes {
        let mut data = json!({"type": kind, "sequence_number": seq});
        data.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        Bytes::from(format!("event: {kind}\ndata: {data}\n\n"))
    }

    fn calls(&self) -> Vec<(String, String)> {
        self.calls.lock().unwrap().clone()
    }

    fn response(status: &str, with_usage: bool) -> Value {
        json!({"id": Self::ID, "object": "response", "status": status, "background": true,
               "model": "gpt-5.4-mini", "output": [],
               "usage": if with_usage {
                   json!({"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500})
               } else { Value::Null }})
    }

    fn answer(&self, req: &RawHttpRequest) -> (u16, Value) {
        self.calls
            .lock()
            .unwrap()
            .push((req.method.to_string(), req.relative_path.clone()));
        let path = req.relative_path.split('?').next().unwrap();
        match (req.method.as_str(), path) {
            ("POST", "/responses") => (200, Self::response("queued", false)),
            ("GET", p) if p == format!("/responses/{}", Self::ID) => {
                (200, Self::response("completed", true))
            }
            ("POST", p) if p == format!("/responses/{}/cancel", Self::ID) => {
                (200, Self::response("cancelled", true))
            }
            _ => (404, json!({"error": {"message": "not found"}})),
        }
    }
}

impl RawTransport for BackgroundUpstream {
    fn send_raw<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        let (status, body) = self.answer(&req);
        Box::pin(async move {
            Ok(RawHttpResponse {
                status,
                headers: vec![],
                body: Bytes::from(serde_json::to_vec(&body).unwrap()),
            })
        })
    }

    fn send_raw_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        let (status, body) = self.answer(&req);
        let completed = || {
            Self::event(
                "response.completed",
                7,
                json!({"response": Self::response("completed", true)}),
            )
        };
        let stream: BoxStream<'static, Result<Bytes, LlmError>> = if status != 200 {
            Box::pin(futures_util::stream::iter([Ok(Bytes::from(
                serde_json::to_vec(&body).unwrap(),
            ))]))
        } else if req.relative_path.contains("starting_after") {
            Box::pin(futures_util::stream::iter([Ok(completed())]))
        } else {
            // A submission with `stream: true`.
            let created = Self::event(
                "response.created",
                0,
                json!({"response": Self::response("queued", false)}),
            );
            let plan = self
                .submission
                .lock()
                .unwrap()
                .take()
                .unwrap_or(Submission::Running);
            match plan {
                Submission::Running => Box::pin(futures_util::stream::iter([
                    Ok(created),
                    Ok(Self::event(
                        "response.in_progress",
                        1,
                        json!({"response": Self::response("in_progress", false)}),
                    )),
                ])),
                Submission::Completes => {
                    Box::pin(futures_util::stream::iter([Ok(created), Ok(completed())]))
                }
                Submission::CompletesAfter(go) => {
                    Box::pin(futures_util::stream::iter([Ok(created)]).chain(
                        futures_util::stream::once(async move {
                            let _ = go.await;
                            Ok(completed())
                        }),
                    ))
                }
                Submission::WritesThenHangs => Box::pin(
                    futures_util::stream::iter([
                        Ok(created),
                        Ok(Self::event(
                            "response.output_text.delta",
                            1,
                            json!({"item_id": "msg_1", "output_index": 0, "content_index": 0,
                                   "delta": "x".repeat(400)}),
                        )),
                    ])
                    .chain(futures_util::stream::pending()),
                ),
            }
        };
        Box::pin(async move {
            Ok(RawHttpStreamResponse {
                status,
                headers: vec![],
                stream,
            })
        })
    }
}

fn background_state(upstream: Arc<BackgroundUpstream>, zdr: bool) -> Arc<GatewayState> {
    let mut ep = EndpointEntry::new("oai", WireProtocol::OpenResponses);
    ep.raw = Some(upstream);
    ep.zdr = zdr;
    let client = Client::builder().register_endpoint(ep).build();
    Arc::new(keyed_state(
        client,
        vec![
            VirtualKeyConfig::from_plaintext("alice", "vk_alice"),
            VirtualKeyConfig::from_plaintext("bob", "vk_bob"),
        ],
    ))
}

fn authed(method: Method, uri: &str, key: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .header("x-connectllm-endpoint", "oai")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// A background Responses request passes through; its owner can retrieve and cancel it on the
/// same endpoint, the final usage is billed once, and nobody else can reach it.
#[tokio::test]
async fn background_responses_are_submitted_retrieved_and_cancelled_through_the_gateway() {
    let upstream = BackgroundUpstream::new();
    let state = background_state(upstream.clone(), false);
    let app = build_router(state.clone());
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true}"#;
    let res = app
        .clone()
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.headers()["x-connectllm-passthrough"], "true");
    let queued = read_body_json(res).await;
    assert_eq!(queued["status"], "queued");
    assert_eq!(upstream.calls()[0], ("POST".into(), "/responses".into()));

    let spent = |state: Arc<GatewayState>, key: &'static str| async move {
        state
            .ledger
            .summary_by_key()
            .await
            .unwrap()
            .into_iter()
            .find(|s| s.key_id == key)
            .map_or(0, |s| s.spent_microdollars)
    };
    let after_submit = spent(state.clone(), "alice").await;
    assert!(
        after_submit < 10,
        "queued submission bills only its input estimate: {after_submit}"
    );

    // Another key cannot see it, and a made-up path never reaches the upstream.
    for (key, id) in [
        ("vk_bob", "resp_bg1"),
        ("vk_alice", "resp_other"),
        ("vk_alice", "resp_bg1%2F..%2Fadmin"),
    ] {
        let res = app
            .clone()
            .oneshot(authed(Method::GET, &format!("/v1/responses/{id}"), key, ""))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND, "{key} {id}");
    }
    let res = app
        .clone()
        .oneshot(authed(
            Method::POST,
            "/v1/responses/resp_bg1/cancel",
            "vk_bob",
            "",
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    assert_eq!(upstream.calls().len(), 1);

    // The owner retrieves it; the completed usage is billed, once.
    for _ in 0..2 {
        let res = app
            .clone()
            .oneshot(authed(
                Method::GET,
                "/v1/responses/resp_bg1",
                "vk_alice",
                "",
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(read_body_json(res).await["status"], "completed");
    }
    assert_eq!(
        upstream.calls()[1..],
        [
            ("GET".into(), "/responses/resp_bg1".into()),
            ("GET".into(), "/responses/resp_bg1".into())
        ]
    );
    let total = spent(state.clone(), "alice").await;
    // 1000 input at $0.75/M plus 500 output at $4.50/M is 3000; the input billed at
    // submission is not billed twice.
    assert!((2990..=3005).contains(&total), "{total}");
    assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    assert_eq!(spent(state.clone(), "bob").await, 0);

    // Cancelling forwards to the same endpoint and relays the answer; usage is not billed twice.
    let res = app
        .clone()
        .oneshot(authed(
            Method::POST,
            "/v1/responses/resp_bg1/cancel",
            "vk_alice",
            "",
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(read_body_json(res).await["status"], "cancelled");
    assert_eq!(
        upstream.calls().last().unwrap(),
        &("POST".to_string(), "/responses/resp_bg1/cancel".to_string())
    );
    assert_eq!(spent(state.clone(), "alice").await, total);
}

/// A background stream cut off early is resumed with `starting_after`; only the documented query
/// parameters reach the upstream.
#[tokio::test]
async fn background_streams_resume_after_a_sequence_number() {
    let upstream = BackgroundUpstream::new();
    let state = background_state(upstream.clone(), false);
    let app = build_router(state.clone());
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true,"stream":true}"#;
    let res = app
        .clone()
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let text = read_body_text(res).await;
    assert!(text.contains("response.created"), "{text}");

    let res = app
        .clone()
        .oneshot(authed(
            Method::GET,
            "/v1/responses/resp_bg1?stream=true&starting_after=1",
            "vk_alice",
            "",
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.headers()["content-type"], "text/event-stream");
    let text = read_body_text(res).await;
    assert!(text.contains("response.completed"), "{text}");
    assert_eq!(
        upstream.calls().last().unwrap(),
        &(
            "GET".to_string(),
            "/responses/resp_bg1?stream=true&starting_after=1".to_string()
        )
    );
    // The resumed stream's completion was billed.
    let spent = state.ledger.summary_by_key().await.unwrap()[0].spent_microdollars;
    assert!((2990..=3005).contains(&spent), "{spent}");

    for bad in [
        "stream=maybe",
        "starting_after=-1",
        "starting_after=1;x",
        "api-version=1",
    ] {
        let res = app
            .clone()
            .oneshot(authed(
                Method::GET,
                &format!("/v1/responses/resp_bg1?{bad}"),
                "vk_alice",
                "",
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST, "{bad}");
    }
}

/// The provider keeps a background response while it runs, so a zero-retention endpoint refuses it.
#[tokio::test]
async fn background_responses_are_refused_on_a_zero_retention_endpoint() {
    let upstream = BackgroundUpstream::new();
    let state = background_state(upstream.clone(), true);
    let res = build_router(state)
        .oneshot(authed(
            Method::POST,
            "/v1/responses",
            "vk_alice",
            r#"{"model":"gpt-5.4-mini","input":"hi","background":true}"#,
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    assert!(upstream.calls().is_empty());
}

/// A gateway over the ledger file at `path`, with the background upstream and keys of
/// [`background_state`].
fn background_state_on(
    upstream: Arc<BackgroundUpstream>,
    zdr: bool,
    path: &std::path::Path,
    key: &LedgerKey,
) -> Arc<GatewayState> {
    let mut ep = EndpointEntry::new("oai", WireProtocol::OpenResponses);
    ep.raw = Some(upstream);
    ep.zdr = zdr;
    let client = Client::builder().register_endpoint(ep).build();
    Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::new(vec![
            VirtualKeyConfig::from_plaintext("alice", "vk_alice"),
            VirtualKeyConfig::from_plaintext("bob", "vk_bob"),
        ]),
        AuditLedger::open(path, key.clone()).unwrap(),
    ))
}

/// Stops a gateway: waits for its ledger writes, then drops it.
async fn stop(state: Arc<GatewayState>) {
    state.ledger.flush().await.unwrap();
    drop(state);
}

async fn alice_spent(state: &GatewayState) -> u64 {
    state
        .ledger
        .summary_by_key()
        .await
        .unwrap()
        .into_iter()
        .find(|s| s.key_id == "alice")
        .map_or(0, |s| s.spent_microdollars)
}

/// Background responses are kept in the ledger: after a restart over the same ledger file the
/// owner still retrieves and cancels its response, no other key reaches it, the final usage is
/// billed once, a settlement from before a restart is not billed again, and a zero-retention
/// endpoint still refuses a submission.
#[tokio::test]
async fn background_responses_survive_a_gateway_restart() {
    let dir = temp_dir("background_restart");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ledger.db");
    let key = LedgerKey::generate().unwrap();
    let upstream = BackgroundUpstream::new();
    let get = |key: &str| authed(Method::GET, "/v1/responses/resp_bg1", key, "");
    let cancel = |key: &str| authed(Method::POST, "/v1/responses/resp_bg1/cancel", key, "");

    let state = background_state_on(upstream.clone(), false, &path, &key);
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true}"#;
    let res = build_router(state.clone())
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(read_body_json(res).await["status"], "queued");
    let submitted = alice_spent(&state).await;
    assert!(submitted < 10, "{submitted}");
    stop(state).await;

    // Restarted: the record came back from the ledger.
    let state = background_state_on(upstream.clone(), false, &path, &key);
    let app = build_router(state.clone());
    for req in [get("vk_bob"), cancel("vk_bob")] {
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }
    assert_eq!(upstream.calls().len(), 1);
    let res = app.clone().oneshot(get("vk_alice")).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(read_body_json(res).await["status"], "completed");
    let total = alice_spent(&state).await;
    assert!((2990..=3005).contains(&total), "{total}");
    assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    stop(state).await;

    // Restarted again: the settlement is remembered, so nothing more is billed.
    let state = background_state_on(upstream.clone(), false, &path, &key);
    let app = build_router(state.clone());
    let res = app.clone().oneshot(get("vk_alice")).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let res = app.clone().oneshot(cancel("vk_alice")).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(read_body_json(res).await["status"], "cancelled");
    assert_eq!(
        upstream.calls().last().unwrap(),
        &("POST".to_string(), "/responses/resp_bg1/cancel".to_string())
    );
    assert_eq!(alice_spent(&state).await, total);
    assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    stop(state).await;

    // A zero-retention endpoint still refuses background work after a restart.
    let state = background_state_on(upstream.clone(), true, &path, &key);
    let calls = upstream.calls().len();
    let res = build_router(state.clone())
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    assert_eq!(upstream.calls().len(), calls);
    stop(state).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// A streamed background submission is remembered as soon as its id shows, so after a restart
/// its owner resumes the stream and the completion is billed once.
#[tokio::test]
async fn streamed_background_responses_resume_after_a_gateway_restart() {
    let dir = temp_dir("background_stream_restart");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ledger.db");
    let key = LedgerKey::generate().unwrap();
    let upstream = BackgroundUpstream::new();

    let state = background_state_on(upstream.clone(), false, &path, &key);
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true,"stream":true}"#;
    let res = build_router(state.clone())
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(read_body_text(res).await.contains("response.created"));
    stop(state).await;

    let state = background_state_on(upstream.clone(), false, &path, &key);
    let app = build_router(state.clone());
    let resume = |key: &str| {
        authed(
            Method::GET,
            "/v1/responses/resp_bg1?stream=true&starting_after=1",
            key,
            "",
        )
    };
    let res = app.clone().oneshot(resume("vk_bob")).await.unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let res = app.clone().oneshot(resume("vk_alice")).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(read_body_text(res).await.contains("response.completed"));
    let total = alice_spent(&state).await;
    assert!((2990..=3005).contains(&total), "{total}");
    stop(state).await;

    let state = background_state_on(upstream.clone(), false, &path, &key);
    let res = build_router(state.clone())
        .oneshot(resume("vk_alice"))
        .await
        .unwrap();
    assert!(read_body_text(res).await.contains("response.completed"));
    assert_eq!(alice_spent(&state).await, total);
    stop(state).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// Reads a streamed response until `marker` shows, leaving the rest unread.
async fn read_until(
    body: &mut (impl futures_util::Stream<Item = Result<Bytes, axum::Error>> + Unpin),
    marker: &str,
) {
    let mut seen = String::new();
    while !seen.contains(marker) {
        let chunk = body.next().await.unwrap().unwrap();
        seen.push_str(&String::from_utf8_lossy(&chunk));
    }
}

/// The final usage of a background response is billed once, whichever connection reports it
/// first: the submitting stream, or a follow-up while that stream is still open. 1000 input at
/// $0.75/M plus 500 output at $4.50/M is 3000.
#[tokio::test]
async fn background_usage_is_billed_once_whichever_connection_reports_it_first() {
    let get = |key: &str| authed(Method::GET, "/v1/responses/resp_bg1", key, "");
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true,"stream":true}"#;

    // The stream shows the final usage, then the owner retrieves the response.
    let upstream = BackgroundUpstream::new();
    upstream.next_submission(Submission::Completes);
    let state = background_state(upstream.clone(), false);
    let app = build_router(state.clone());
    let res = app
        .clone()
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert!(read_body_text(res).await.contains("response.completed"));
    wait_for_events(&state.ledger, 1).await;
    let res = app.clone().oneshot(get("vk_alice")).await.unwrap();
    assert_eq!(read_body_json(res).await["status"], "completed");
    state.ledger.flush().await.unwrap();
    let total = alice_spent(&state).await;
    assert!((2990..=3005).contains(&total), "{total}");
    assert_eq!(state.ledger.event_count().await.unwrap(), 1);

    // A retrieval settles it while the submitting stream is still open; the stream's own
    // event then bills nothing more.
    let upstream = BackgroundUpstream::new();
    let (go, wait) = tokio::sync::oneshot::channel();
    upstream.next_submission(Submission::CompletesAfter(wait));
    let state = background_state(upstream.clone(), false);
    let app = build_router(state.clone());
    let res = app
        .clone()
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    let mut body = res.into_body().into_data_stream();
    read_until(&mut body, "response.created").await;
    let res = app.clone().oneshot(get("vk_alice")).await.unwrap();
    assert_eq!(read_body_json(res).await["status"], "completed");
    let settled = alice_spent(&state).await;
    assert!((2990..=3005).contains(&settled), "{settled}");
    go.send(()).unwrap();
    read_until(&mut body, "response.completed").await;
    while body.next().await.is_some() {}
    wait_for_events(&state.ledger, 2).await;
    state.ledger.flush().await.unwrap();
    assert_eq!(alice_spent(&state).await, settled);

    // Two retrievals at once bill it once.
    let upstream = BackgroundUpstream::new();
    let state = background_state(upstream.clone(), false);
    let app = build_router(state.clone());
    let res = app
        .clone()
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert!(read_body_text(res).await.contains("response.created"));
    let (a, b) = tokio::join!(
        app.clone().oneshot(get("vk_alice")),
        app.clone().oneshot(get("vk_alice"))
    );
    assert_eq!(a.unwrap().status(), StatusCode::OK);
    assert_eq!(b.unwrap().status(), StatusCode::OK);
    state.ledger.flush().await.unwrap();
    let total = alice_spent(&state).await;
    assert!((2990..=3005).contains(&total), "{total}");
}

/// A client that leaves the submitting stream is billed an estimate of what it saw (the input
/// estimate and 400 characters, about 100 output tokens); after a restart, the retrieval bills
/// only the rest of the final usage, not the estimated output again.
#[tokio::test]
async fn a_background_stream_the_client_left_is_topped_up_to_the_final_usage() {
    let dir = temp_dir("background_left");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ledger.db");
    let key = LedgerKey::generate().unwrap();
    let upstream = BackgroundUpstream::new();
    upstream.next_submission(Submission::WritesThenHangs);

    let state = background_state_on(upstream.clone(), false, &path, &key);
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true,"stream":true}"#;
    let res = build_router(state.clone())
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    let mut body = res.into_body().into_data_stream();
    read_until(&mut body, "xxxx").await;
    drop(body);
    wait_for_events(&state.ledger, 1).await;
    let estimate = alice_spent(&state).await;
    // About 100 output tokens at $4.50/M, and the input estimate.
    assert!((450..500).contains(&estimate), "{estimate}");
    stop(state).await;

    let state = background_state_on(upstream.clone(), false, &path, &key);
    let res = build_router(state.clone())
        .oneshot(authed(
            Method::GET,
            "/v1/responses/resp_bg1",
            "vk_alice",
            "",
        ))
        .await
        .unwrap();
    assert_eq!(read_body_json(res).await["status"], "completed");
    let total = alice_spent(&state).await;
    assert!((2990..=3005).contains(&total), "{total}");
    assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    stop(state).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// A gateway that stops mid-stream (here the stream is leaked, so neither it nor its meter is
/// ever dropped, as in a crash) leaves the stream's budget hold pending. Reconciling it offline
/// counts toward the background response, so after a restart the retrieval bills only the rest
/// of the final usage, not all of it on top of the reconciled amount.
#[tokio::test]
async fn a_reconciled_stream_hold_counts_toward_its_background_response() {
    let dir = temp_dir("background_reconcile");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ledger.db");
    let ledger_key = LedgerKey::generate().unwrap();
    let upstream = BackgroundUpstream::new();
    upstream.next_submission(Submission::WritesThenHangs);
    let budgeted = |upstream: Arc<BackgroundUpstream>| {
        let mut ep = EndpointEntry::new("oai", WireProtocol::OpenResponses);
        ep.raw = Some(upstream);
        let client = Client::builder().register_endpoint(ep).build();
        let mut alice = VirtualKeyConfig::from_plaintext("alice", "vk_alice");
        alice.max_budget_microdollars = Some(10_000_000);
        Arc::new(GatewayState::new(
            client,
            VirtualKeyStore::new(vec![alice]),
            AuditLedger::open(&path, ledger_key.clone()).unwrap(),
        ))
    };

    let state = budgeted(upstream.clone());
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true,"stream":true}"#;
    let res = build_router(state.clone())
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    let mut body = res.into_body().into_data_stream();
    read_until(&mut body, "xxxx").await;
    std::mem::forget(body);
    state.ledger.flush().await.unwrap();
    assert_eq!(state.ledger.event_count().await.unwrap(), 0);
    let pending = state.ledger.pending_spend().await.unwrap();
    assert_eq!(pending.len(), 1);
    drop(state);

    // Offline, the operator bills the hold at what the stream had shown: the input estimate
    // and about 100 output tokens.
    let ledger = AuditLedger::open(&path, ledger_key.clone()).unwrap();
    let mut entry = connectllm_gateway::AuditEntry::default();
    entry.key_id = "alice".into();
    entry.request_id = pending[0].request_id.clone();
    entry.input_tokens = 10;
    entry.output_tokens = 100;
    entry.cost_microdollars = 458;
    entry.status = 499;
    entry.usage_source = Some("estimated".into());
    ledger.reconcile_pending(entry).await.unwrap();
    assert!(ledger.pending_spend().await.unwrap().is_empty());
    ledger.flush().await.unwrap();
    drop(ledger);

    let state = budgeted(upstream.clone());
    let res = build_router(state.clone())
        .oneshot(authed(
            Method::GET,
            "/v1/responses/resp_bg1",
            "vk_alice",
            "",
        ))
        .await
        .unwrap();
    assert_eq!(read_body_json(res).await["status"], "completed");
    let total = alice_spent(&state).await;
    assert!((2990..=3005).contains(&total), "{total}");
    assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    stop(state).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// `gemini_stream_resume` on a `gemini_generate` endpoint resumes a stream that drops after a
/// checkpoint; without it the stream ends with an error after the partial output.
#[tokio::test]
async fn gemini_stream_resume_is_set_from_the_endpoint_config() {
    fn chunk(text: &str, checkpoint: Option<&str>, finish: bool) -> String {
        let mut candidate = json!({"content": {"role": "model", "parts": [{"text": text}]}});
        if let Some(token) = checkpoint {
            candidate["continuationToken"] = json!(token);
        }
        if finish {
            candidate["finishReason"] = json!("STOP");
        }
        format!(
            "data: {}\n\n",
            json!({"candidates": [candidate],
                   "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}})
        )
    }
    async fn run(resume: Option<bool>) -> (String, Vec<Value>) {
        let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
        let log = seen.clone();
        let upstream = axum::Router::new().fallback(move |body: Bytes| {
            let log = log.clone();
            async move {
                let body: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let resumed = body.get("continuationToken").is_some();
                log.lock().unwrap().push(body);
                let frames: Vec<Result<Bytes, std::io::Error>> = if resumed {
                    vec![Ok(Bytes::from(chunk("gamma", None, true)))]
                } else {
                    vec![
                        Ok(Bytes::from(chunk("Alpha ", None, false))),
                        Ok(Bytes::from(chunk("beta ", Some("ckpt_1"), false))),
                        Ok(Bytes::from(chunk("LOST", None, false))),
                        Err(std::io::Error::other("connection reset")),
                    ]
                };
                axum::response::Response::builder()
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(async_stream::stream! {
                        for frame in frames {
                            if frame.is_err() {
                                // Let the earlier frames reach the client first.
                                tokio::time::sleep(Duration::from_millis(150)).await;
                            }
                            yield frame;
                        }
                    }))
                    .unwrap()
            }
        });
        let addr = common::spawn_upstream(upstream).await;
        let mut ep = EndpointConfig::default();
        ep.id = "gem".into();
        ep.protocol = "gemini_generate".into();
        ep.base_url = format!("http://{addr}/v1beta");
        ep.gemini_stream_resume = resume;
        let client = ProviderRegistry::with_builtins()
            .apply_endpoints(&[ep], Client::builder())
            .unwrap()
            .build();
        let mut state = keyed_state(client, vec![]);
        state.enable_passthrough = false;
        let res = build_router(Arc::new(state))
            .oneshot(post_with(
                "/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse",
                &[("x-connectllm-endpoint", "gem")],
                r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            ))
            .await
            .unwrap();
        let text = tokio::time::timeout(Duration::from_secs(10), read_body_text(res))
            .await
            .unwrap();
        let seen = seen.lock().unwrap().clone();
        (text, seen)
    }

    let (text, seen) = run(Some(true)).await;
    assert_eq!(seen.len(), 2, "{text}");
    assert_eq!(seen[1]["continuationToken"], "ckpt_1");
    assert!(
        text.contains("Alpha ") && text.contains("beta ") && text.contains("gamma"),
        "{text}"
    );
    assert!(!text.contains("LOST"), "{text}");

    for off in [None, Some(false)] {
        let (text, seen) = run(off).await;
        assert_eq!(seen.len(), 1, "{text}");
        assert!(!text.contains("gamma"), "{text}");
    }
}

/// The Gemini continuation options belong to the Gemini protocols only.
#[test]
fn gemini_continuation_options_are_refused_on_other_protocols() {
    let config = |protocol: &str| -> connectllm_gateway::GatewayConfig {
        serde_json::from_value(json!({"endpoints": [{
            "id": "ep", "protocol": protocol, "base_url": "http://127.0.0.1:1",
            "gemini_max_continuations": 2, "gemini_stream_resume": true}]}))
        .unwrap()
    };
    assert!(config("openai_chat").validate().is_err());
    assert!(config("gemini_generate").validate().is_ok());
    assert!(config("vertex_generate").validate().is_ok());
}

#[tokio::test]
async fn openai_stream_preserves_http_error() {
    let mut ep = EndpointEntry::new("mock", WireProtocol::OpenAiChat);
    ep.raw = Some(Arc::new(RateLimited));
    let client = Client::builder().register_endpoint(ep).build();
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("tenant", "vk_tenant")],
    ));
    let app = build_router(state);
    let resp = app
        .oneshot(post_with(
            "/v1/chat/completions",
            &[
                ("x-api-key", "vk_tenant"),
                ("x-connectllm-endpoint", "mock"),
            ],
            r#"{"model":"gpt-5.4-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), 429);
    assert_eq!(read_body_text(resp).await, RateLimited::BODY);
}

#[tokio::test]
async fn resume_settles_before_terminal_delivery() {
    let state = background_state(BackgroundUpstream::new(), false);
    let app = build_router(state.clone());
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true}"#;
    let res = app
        .clone()
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    let res = app
        .oneshot(authed(
            Method::GET,
            "/v1/responses/resp_bg1?stream=true&starting_after=1",
            "vk_alice",
            "",
        ))
        .await
        .unwrap();
    let mut body = res.into_body().into_data_stream();
    // The consumer has no reason to poll again once it sees the terminal event.
    let first = body.next().await.unwrap().unwrap();
    assert!(
        std::str::from_utf8(&first)
            .unwrap()
            .contains("response.completed")
    );
    drop(body);
    let spent = state.ledger.summary_by_key().await.unwrap()[0].spent_microdollars;
    assert_eq!(spent, 3000);
}

#[tokio::test]
async fn anthropic_stream_matches_unary_tool_cost() {
    let raw = Arc::new(ScriptedRaw::new(
        |_| {
            (200,Bytes::from_static(br#"{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":10,"server_tool_use":{"web_search_requests":1}}}"#))
        },
        |_| {
            vec![
                "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":0}}}\n\n",
                "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":10,\"server_tool_use\":{\"web_search_requests\":1}}}\n\n",
                "data: {\"type\":\"message_stop\"}\n\n",
            ]
        },
    ));
    let ep = raw_endpoint("mock", WireProtocol::AnthropicMessages, raw);
    let client = Client::builder().register_endpoint(ep).build();
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("tenant", "vk_tenant")],
    ));
    let app = build_router(state.clone());
    let mut prev = 0;
    for stream in [false, true] {
        let payload = json!({
            "model": "claude-opus-5-5", "stream": stream, "max_tokens": 12,
            "messages": [{"role":"user","content":"hi"}]
        })
        .to_string();
        let r = app
            .clone()
            .oneshot(post_with(
                "/v1/messages",
                &[
                    ("x-api-key", "vk_tenant"),
                    ("x-connectllm-endpoint", "mock"),
                ],
                payload,
            ))
            .await
            .unwrap();
        assert_eq!(r.status(), 200);
        let _ = read_body_text(r).await;
        let spent = state.ledger.summary_by_key().await.unwrap()[0].spent_microdollars;
        assert_eq!(spent - prev, 14200, "stream={stream}");
        prev = spent;
    }
}

#[tokio::test]
async fn startup_verification_warms_incremental_checks() {
    let dir = temp_dir("review_rescan");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("audit.db");
    let ledger = AuditLedger::open(&path, LedgerKey::generate().unwrap()).unwrap();
    for i in 0..3 {
        let mut row = connectllm_gateway::AuditEntry::default();
        row.request_id = i.to_string();
        row.key_id = "a".to_string();
        row.cost_microdollars = 1;
        ledger.record(row).await.unwrap();
    }
    assert_eq!(ledger.verify_hash_chain().await.unwrap(), 3);
    let after_full = ledger
        .verify(VerifyMode::Incremental)
        .await
        .unwrap()
        .newly_verified;
    let next = ledger
        .verify(VerifyMode::Incremental)
        .await
        .unwrap()
        .newly_verified;
    drop(ledger);
    let _ = std::fs::remove_dir_all(dir);
    assert_eq!((after_full, next), (0, 0));
}

#[tokio::test]
async fn same_model_has_same_output_reservation() {
    let ep = raw_endpoint(
        "ep",
        WireProtocol::OpenAiChat,
        Arc::new(ScriptedRaw::new(anthropic_ok_unary, no_stream)),
    );
    let client = Client::builder().register_endpoint(ep).build();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "vk_tenant");
    key.max_budget_microdollars = Some(100_000);
    let state = Arc::new(keyed_state(client, vec![key]));
    let app = build_router(state);
    for model in ["gpt-5.4-mini", "gpt-5.4-mini:nitro"] {
        let req = post_with(
            "/v1/chat/completions",
            &[("x-api-key", "vk_tenant"), ("x-connectllm-endpoint", "ep")],
            json!({"model":model,"messages":[{"role":"user","content":"hi"}]}).to_string(),
        );
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 429, "{model}");
    }
}

#[tokio::test]
async fn resumed_completion_requires_a_successful_ledger_write() {
    let dir = temp_dir("resume_write_failure");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("ledger.db");
    let key = LedgerKey::generate().unwrap();
    let upstream = BackgroundUpstream::new();
    let state = background_state_on(upstream.clone(), false, &path, &key);
    let submit = r#"{"model":"gpt-5.4-mini","input":"hi","background":true}"#;
    let res = build_router(state.clone())
        .oneshot(authed(Method::POST, "/v1/responses", "vk_alice", submit))
        .await
        .unwrap();
    assert_eq!(read_body_json(res).await["status"], "queued");
    let mut reader = background_state(upstream, false);
    Arc::get_mut(&mut reader).unwrap().ledger =
        Arc::new(AuditLedger::open_read_only(&path, key).unwrap());
    let resume = || {
        authed(
            Method::GET,
            "/v1/responses/resp_bg1?stream=true&starting_after=1",
            "vk_alice",
            "",
        )
    };
    let res = build_router(reader).oneshot(resume()).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(
        res.into_body()
            .into_data_stream()
            .next()
            .await
            .unwrap()
            .is_err()
    );
    let res = build_router(state.clone()).oneshot(resume()).await.unwrap();
    assert!(read_body_text(res).await.contains("response.completed"));
    assert_eq!(alice_spent(&state).await, 3000);
    stop(state).await;
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn queued_work_keeps_budget_until_completion_across_restart() {
    let dir = temp_dir("queue_budget");
    let path = dir.join("ledger.db");
    let key = LedgerKey::generate().unwrap();
    let open = || {
        let mut ep = EndpointEntry::new("oai", WireProtocol::OpenResponses);
        ep.raw = Some(BackgroundUpstream::new());
        let mut alice = VirtualKeyConfig::from_plaintext("alice", "vk_alice");
        alice.max_budget_microdollars = Some(3000);
        Arc::new(GatewayState::new(
            Client::builder().register_endpoint(ep).build(),
            VirtualKeyStore::new(vec![alice]),
            AuditLedger::open(&path, key.clone()).unwrap(),
        ))
    };
    let submit = || {
        authed(
            Method::POST,
            "/v1/responses",
            "vk_alice",
            r#"{"model":"gpt-5.4-mini","input":"hi","background":true,"max_output_tokens":500}"#,
        )
    };
    let state = open();
    assert_eq!(
        build_router(state.clone())
            .oneshot(submit())
            .await
            .unwrap()
            .status(),
        200
    );
    let pending = state.ledger.pending_spend().await.unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].estimated_microdollars, 2250);
    assert_eq!(
        build_router(state.clone())
            .oneshot(submit())
            .await
            .unwrap()
            .status(),
        429
    );
    stop(state).await;
    let state = open();
    assert_eq!(
        build_router(state.clone())
            .oneshot(submit())
            .await
            .unwrap()
            .status(),
        429
    );
    for _ in 0..2 {
        let get = authed(Method::GET, "/v1/responses/resp_bg1", "vk_alice", "");
        assert_eq!(
            build_router(state.clone())
                .oneshot(get)
                .await
                .unwrap()
                .status(),
            200
        );
        assert!(state.ledger.pending_spend().await.unwrap().is_empty());
    }
    assert_eq!(state.ledger.event_count().await.unwrap(), 2);
    stop(state).await;
}

#[cfg(feature = "response-cache")]
#[tokio::test]
async fn opted_in_cache_is_per_key_and_hits_are_free() {
    let chat = Arc::new(SlowChat {
        delay: Duration::ZERO,
        cost: 100,
        calls: AtomicUsize::new(0),
    });
    let ep = EndpointEntry::new("slow", WireProtocol::OpenAiChat).with_chat(chat.clone());
    let mut state = keyed_state(
        Client::builder().register_endpoint(ep).build(),
        vec![
            VirtualKeyConfig::from_plaintext("one", "vk1"),
            VirtualKeyConfig::from_plaintext("two", "vk2"),
        ],
    );
    state.enable_response_cache = true;
    state.enable_passthrough = false;
    let state = Arc::new(state);
    for (key, mode, text, hit) in [
        ("vk1", "allow", "hi", false),
        ("vk1", "allow", "hi", true),
        ("vk2", "allow", "hi", false),
        ("vk1", "off", "hi", false),
        ("vk1", "allow", "hello", false),
    ] {
        let res=build_router(state.clone()).oneshot(post_with("/v1/chat/completions",
            &[("x-api-key",key),("x-connectllm-cache",mode),("x-connectllm-endpoint","slow")],
            json!({"model":"gpt-5.4-mini","store":false,"temperature":0,"messages":[{"role":"user","content":text}]}).to_string())).await.unwrap();
        assert_eq!(res.status(), 200);
        assert_eq!(res.headers().contains_key("x-connectllm-cache"), hit);
        assert_eq!(
            read_body_json(res).await["choices"][0]["message"]["content"],
            "ok"
        );
    }
    assert_eq!(chat.calls.load(Ordering::SeqCst), 4);
    assert_eq!(state.ledger.event_count().await.unwrap(), 5);
    assert_eq!(
        state.ledger.key_spent_microdollars("one").await.unwrap(),
        300
    );
}

struct PartialReport;

impl ChatModel for PartialReport {
    fn capabilities(&self, _: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        _: &'a CallContext,
        _: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async { unreachable!() })
    }

    fn chat_stream<'a>(
        &'a self,
        _: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let mut early = Usage::default();
            early.reported = true;
            early.input_tokens = 100;
            early.cached_input_tokens = Some(50);
            early.output_tokens = 1;
            let mut late = Usage::default();
            late.reported = true;
            late.missing_input = true;
            late.output_tokens = 40;
            late.reasoning_tokens = Some(30);
            let mut provenance = connectllm_core::ErrorProvenance::for_endpoint("ep");
            provenance.usage = Some(late);
            let events = [
                Ok(StreamEvent::MessageStart {
                    endpoint: "ep".into(),
                    model: req.model,
                    provider_request_id: None,
                }),
                Ok(StreamEvent::TextDelta {
                    block_index: 0,
                    text: "hi".into(),
                    logprob: None,
                }),
                Ok(StreamEvent::UsageUpdate { usage: early }),
                Err(LlmError::Transient {
                    message: "interrupted".into(),
                    provenance: Box::new(provenance),
                }),
            ];
            Ok(Box::pin(futures_util::stream::iter(events)) as BoxStream<'static, _>)
        })
    }
}

#[tokio::test]
async fn translated_stream_bills_error_usage_before_delivery() {
    let ep = EndpointEntry::new("ep", WireProtocol::OpenAiChat).with_chat(Arc::new(PartialReport));
    let client = Client::builder().register_endpoint(ep).build();
    let mut expected = Usage::default();
    expected.input_tokens = 100;
    expected.cached_input_tokens = Some(50);
    expected.output_tokens = 40;
    expected.reasoning_tokens = Some(30);
    let cost = expected
        .estimate_cost_microdollars(client.catalog().billable_price("gpt-5.4-mini").unwrap());
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("one", "vk1")],
    ));
    let response = build_router(state.clone())
        .oneshot(post_with(
            "/v1/chat/completions",
            &[("x-api-key", "vk1"), ("x-connectllm-endpoint", "ep")],
            r#"{"model":"gpt-5.4-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let mut body = response.into_body().into_data_stream();
    loop {
        let bytes = body.next().await.expect("expected error frame").unwrap();
        if String::from_utf8_lossy(&bytes).contains("\"error\"") {
            break;
        }
    }
    // No further polls, including for [DONE].
    assert_eq!(state.ledger.event_count().await.unwrap(), 1);
    assert_eq!(
        state.ledger.key_spent_microdollars("one").await.unwrap(),
        cost
    );
    let metrics = state.metrics.render_prometheus();
    assert!(metrics.contains(r#"connectllm_request_duration_seconds_bucket{endpoint="ep",model="gpt-5.4-mini",le="+Inf"} 1"#),"{metrics}");
    drop(body);
}

#[cfg(feature = "response-cache")]
mod cache_tests {
    use super::*;
    use connectllm_gateway::{ResponseCacheConfig, Reuse};

    fn configured(ep: EndpointEntry, revision: &str, path: Option<String>) -> Arc<GatewayState> {
        let id = ep.id.clone();
        let client = Client::builder().register_endpoint(ep).build();
        let mut state = keyed_state(client, vec![VirtualKeyConfig::from_plaintext("a", "vk1")]);
        let config = ResponseCacheConfig {
            mode: Reuse::Auto,
            sqlite_path: path,
            revisions: [(id, revision.into())].into(),
            ..Default::default()
        };
        state.configure_response_cache(config).unwrap();
        Arc::new(state)
    }

    fn chat() -> Request<Body> {
        post_with(
            "/v1/chat/completions",
            &[("x-api-key", "vk1")],
            r#"{"model":"gpt-5.4-mini","store":false,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
        )
    }

    #[tokio::test]
    async fn semantic_reuse_requires_explicit_consent_and_separates_exact_entries() {
        let mock = Arc::new(SlowChat {
            delay: Duration::ZERO,
            cost: 100,
            calls: AtomicUsize::new(0),
        });
        let mut state = configured(
            EndpointEntry::new("a", WireProtocol::OpenAiChat).with_chat(mock.clone()),
            "v1",
            None,
        );
        Arc::get_mut(&mut state)
            .unwrap()
            .set_semantic_key(|text| matches!(text, "hi" | "hello").then(|| "hi".into()))
            .unwrap();
        let router = build_router(state);
        for (input, consent, hit) in [
            ("hi", "allow", false),
            ("hi", "semantic", false),
            ("hello", "semantic", true),
            ("hello", "allow", false),
            ("other", "semantic", false),
        ] {
            let response = router.clone().oneshot(post_with(
                "/v1/chat/completions", &[("x-api-key","vk1"),("x-connectllm-cache",consent)],
                json!({"model":"gpt-5.4-mini","temperature":0,"store":false,"messages":[{"role":"user","content":input}]}).to_string()
            )).await.unwrap();
            assert_eq!(response.status(), 200);
            assert_eq!(response.headers().contains_key("x-connectllm-cache"), hit);
        }
        assert_eq!(mock.calls.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn concurrent_misses_share_only_a_successful_settled_response() {
        let mock = Arc::new(SlowChat {
            delay: Duration::from_millis(30),
            cost: 100,
            calls: AtomicUsize::new(0),
        });
        let state = configured(
            EndpointEntry::new("a", WireProtocol::OpenAiChat).with_chat(mock.clone()),
            "v1",
            None,
        );
        let router = build_router(state.clone());
        let requests = (0..8).map(|_| router.clone().oneshot(chat()));
        let mut hits = 0;
        for r in futures_util::future::join_all(requests).await {
            let r = r.unwrap();
            assert_eq!(r.status(), 200);
            hits += usize::from(r.headers().contains_key("x-connectllm-cache"));
        }
        assert_eq!(hits, 7);
        assert_eq!(mock.calls.load(Ordering::SeqCst), 1);
        assert_eq!(state.ledger.event_count().await.unwrap(), 8);
        assert_eq!(state.ledger.key_spent_microdollars("a").await.unwrap(), 100);
    }

    #[tokio::test]
    async fn native_cache_restarts_and_revision_changes_invalidate() {
        let raw = Arc::new(ScriptedRaw::new(
            |_| {
                (200,Bytes::from_static(br#"{"id":"result","model":"gpt-5.4-mini","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#))
            },
            no_stream,
        ));
        let path = temp_dir("response_cache").join("cache.db");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        for (rev, hit) in [("v1", false), ("v1", true), ("v2", false)] {
            let mut ep = raw_endpoint("a", WireProtocol::OpenAiChat, raw.clone());
            ep.zdr = false;
            let router = build_router(configured(ep, rev, Some(path.display().to_string())));
            let response = router.clone().oneshot(chat()).await.unwrap();
            assert_eq!(response.status(), 200);
            assert_eq!(response.headers().contains_key("x-connectllm-cache"), hit);
            let mut bypass = chat();
            bypass
                .headers_mut()
                .insert("x-connectllm-cache", "off".parse().unwrap());
            let res = router.oneshot(bypass).await.unwrap();
            assert!(!res.headers().contains_key("x-connectllm-cache"));
        }
        assert_eq!(raw.seen.lock().unwrap().paths.len(), 5);
    }

    #[tokio::test]
    async fn embedding_cache_respects_retention_and_dimensions() {
        for zdr in [false, true] {
            let ep = EndpointEntry::new("gem", WireProtocol::OpenAiChat)
                .with_embeddings(Arc::new(FixedEmbed))
                .with_zdr(zdr);
            let state = configured(ep, "revision-1", None);
            for (dim, hit) in [(None, false), (None, true), (Some(2), false)] {
                let mut req = json!({"model":"text-embedding-3-small","input":"hi"});
                if let Some(dim) = dim {
                    req["dimensions"] = json!(dim);
                }
                let r = build_router(state.clone())
                    .oneshot(post_with(
                        "/v1/embeddings",
                        &[("x-api-key", "vk1")],
                        req.to_string(),
                    ))
                    .await
                    .unwrap();
                assert_eq!(r.status(), 200);
                assert_eq!(r.headers().contains_key("x-connectllm-cache"), hit && !zdr);
                assert_eq!(
                    read_body_json(r).await["data"][0]["embedding"],
                    json!([0.5, 0.5])
                );
            }
        }
    }
}

#[tokio::test]
async fn sdk_plugin_and_manifest_enforce_declared_models_before_dispatch() {
    struct Example;
    impl connectllm_engine::ProviderPlugin for Example {
        fn name(&self) -> &str {
            "example"
        }
        fn register(
            &self,
            id: String,
            _: &connectllm_engine::transport::HttpTransport,
        ) -> Result<EndpointEntry, LlmError> {
            Ok(
                EndpointEntry::custom(id, self.name()).with_chat(Arc::new(SlowChat {
                    delay: Duration::ZERO,
                    cost: 1,
                    calls: AtomicUsize::new(0),
                })),
            )
        }
    }
    let registry = ProviderRegistry::with_builtins()
        .with_plugin(Example)
        .unwrap();
    assert!(registry.clone().with_plugin(Example).is_err());
    let mut ep = EndpointConfig::default();
    ep.id = "a".into();
    ep.protocol = "example".into();
    let model = connectllm_gateway::ModelDeclaration {
        context_window: 8192,
        max_output_tokens: 1024,
        pricing: Some(ModelPricing::default()),
        ..Default::default()
    };
    ep.models.insert("example-mini".into(), model);
    let client = registry
        .apply_endpoints(&[ep], Client::builder())
        .unwrap()
        .build();
    assert!(client.catalog().billable_price("example-mini").is_some());
    assert_eq!(
        client
            .capabilities("a", "example-mini")
            .unwrap()
            .context_window,
        8192
    );
    assert!(!client.accepts_model("a", "gpt-5.4-mini"));
    let state = Arc::new(keyed_state(
        client,
        vec![VirtualKeyConfig::from_plaintext("a", "vk1")],
    ));
    let router = build_router(state);
    let listing = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("x-api-key", "vk1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let listing = read_body_json(listing).await;
    let rows = listing["data"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "example-mini");
    assert_eq!(rows[0]["endpoint"], "a");
    assert_eq!(rows[0]["context_window"], 8192);
    for (stream, status) in [(true, 400), (false, 200)] {
        let response = router.clone().oneshot(post_with("/v1/chat/completions",&[("x-api-key","vk1"),("x-connectllm-endpoint","a")],
            json!({"model":"example-mini","stream":stream,"messages":[{"role":"user","content":"hi"}]}).to_string()
        )).await.unwrap();
        assert_eq!(response.status(), status);
    }
}

#[cfg(feature = "redis-cache")]
#[tokio::test]
#[ignore = "requires a disposable CONNECTLLM_TEST_REDIS_URL"]
async fn redis_shared_hits_preserve_isolation_accounting_and_expiry() {
    use connectllm_gateway::{RedisCacheConfig, ResponseCacheConfig, Reuse};
    // Each request opens a new connection. Allow for CI scheduling delays
    // and keep the entry alive through the second connection's deadline.
    const TTL_SECONDS: u64 = 3;
    let run = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let mock = Arc::new(SlowChat {
        delay: Duration::ZERO,
        cost: 100,
        calls: AtomicUsize::new(0),
    });
    for (i, (ns, rev, token, hit)) in [
        ("one", "v1", "vk1", false),
        ("one", "v1", "vk1", true),
        ("two", "v1", "vk1", false),
        ("one", "v2", "vk1", false),
        ("one", "v1", "vk2", false),
        ("one", "v1", "vk1", false),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 5 {
            tokio::time::sleep(Duration::from_millis(TTL_SECONDS * 1000 + 100)).await;
        }
        let ep = EndpointEntry::new("a", WireProtocol::OpenAiChat).with_chat(mock.clone());
        let client = Client::builder().register_endpoint(ep).build();
        let mut state = keyed_state(client, vec![VirtualKeyConfig::from_plaintext("a", token)]);
        state
            .configure_response_cache(ResponseCacheConfig {
                mode: Reuse::Auto,
                ttl_seconds: TTL_SECONDS,
                revisions: [("a".into(), rev.into())].into(),
                redis: Some(RedisCacheConfig {
                    url_env: "CONNECTLLM_TEST_REDIS_URL".into(),
                    namespace: format!("test-{run}-{ns}"),
                    timeout_ms: 1000,
                }),
                ..Default::default()
            })
            .unwrap();
        assert!(state.set_semantic_key(|_| Some("class".into())).is_err());
        let state = Arc::new(state);
        let response = build_router(state.clone()).oneshot(post_with(
            "/v1/chat/completions", &[("x-api-key", token)],
            r#"{"model":"gpt-5.4-mini","store":false,"temperature":0,"messages":[{"role":"user","content":"hi"}]}"#,
        )).await.unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(
            response.headers().contains_key("x-connectllm-cache"),
            hit,
            "request {i}"
        );
        assert_eq!(
            state.ledger.key_spent_microdollars("a").await.unwrap(),
            if hit { 0 } else { 100 }
        );
        assert_eq!(state.ledger.event_count().await.unwrap(), 1);
    }
    assert_eq!(mock.calls.load(Ordering::SeqCst), 5);
}
