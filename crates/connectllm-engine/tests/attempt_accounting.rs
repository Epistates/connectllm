//! Attempt accounting against the built-in HTTP transport: definite provider rejections
//! settle at zero, sends that never happened are never dispatched, credential requests made
//! while signing stay outside the attempt, and only an adapter's own price confirms a bill.
#![cfg(feature = "openai")]

mod common;
use common::{MockHttpServer, MockResp};
use connectllm_core::{
    AttemptOutcome, AttemptQuote, AttemptReceipt, AuthSigner, BoxFuture, CallContext, ChatModel,
    ChatRequest, ChatResponse, FinishReason, LlmError, Measurement, Message, ModelCapabilities,
    ResponseMeta, TrustedHostPolicy, Usage,
};
use connectllm_engine::accounting::{AttemptEvent, AttemptSink};
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::interceptor::BudgetGuardInterceptor;
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use connectllm_engine::{Client, EndpointEntry};
use serde_json::json;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MODEL: &str = "gpt-5.4";

fn request() -> ChatRequest {
    ChatRequest::new(MODEL, vec![Message::user("hi")]).with_max_output_tokens(100)
}

fn ok_body() -> serde_json::Value {
    json!({
        "model": MODEL,
        "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1}
    })
}

#[derive(Default)]
struct Ledger {
    admissions: Vec<AttemptQuote>,
    receipts: Vec<AttemptReceipt>,
}

/// Approves every admission and records what the sink saw.
fn sink() -> (AttemptSink, Arc<Mutex<Ledger>>) {
    let (sink, mut rx) = AttemptSink::channel(16, Duration::from_secs(2));
    let ledger = Arc::new(Mutex::new(Ledger::default()));
    let log = ledger.clone();
    tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                AttemptEvent::Admit { quote, reply } => {
                    log.lock().unwrap().admissions.push(quote);
                    let _ = reply.send(true);
                }
                AttemptEvent::Receipt(r) => log.lock().unwrap().receipts.push(r),
            }
        }
    });
    (sink, ledger)
}

/// Receipts are sent without awaiting storage; give the worker a moment to read them.
async fn settled(ledger: &Mutex<Ledger>, receipts: usize) {
    for _ in 0..200 {
        if ledger.lock().unwrap().receipts.len() >= receipts {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("expected {receipts} receipts");
}

fn openai(base: &str, sink: AttemptSink, guard: BudgetGuardInterceptor) -> Client {
    Client::builder()
        .with_attempt_sink(sink)
        .with_interceptor(guard)
        .with_openai_chat("ep", base, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .build()
}

/// The admission quote for one request, read from a call that succeeds without a cap.
async fn quote_upper() -> u64 {
    let server = MockHttpServer::start(|_, _| MockResp::json(200, ok_body()));
    let (sink, ledger) = sink();
    let client = openai(&server.base_url, sink, BudgetGuardInterceptor::new(None));
    client
        .chat(&CallContext::pinned("ep", MODEL), request())
        .await
        .unwrap();
    let upper = ledger.lock().unwrap().admissions[0].upper_microdollars;
    upper.expect("the catalog prices the test model")
}

#[tokio::test]
async fn auth_refresh_fits_under_a_call_cap_of_one_and_a_half_quotes() {
    let upper = quote_upper().await;
    let server = MockHttpServer::start(|_, idx| {
        if idx == 0 {
            MockResp::json(401, json!({"error": {"message": "expired"}}))
        } else {
            MockResp::json(200, ok_body())
        }
    });
    let (sink, ledger) = sink();
    let client = openai(&server.base_url, sink, BudgetGuardInterceptor::new(None));
    let ctx = CallContext::pinned("ep", MODEL)
        .with_request_id("owner")
        .with_budget_cap_microdollars(upper + upper / 2);
    client.chat(&ctx, request()).await.unwrap();
    settled(&ledger, 2).await;
    let ledger = ledger.lock().unwrap();
    let [rejected, success] = &ledger.receipts[..] else {
        panic!("expected two receipts, got {:?}", ledger.receipts)
    };
    assert_eq!(rejected.outcome, AttemptOutcome::Failed);
    assert_eq!(rejected.measurement, Measurement::NotBilled);
    assert_eq!(rejected.retained_microdollars, Some(0));
    assert_eq!(rejected.estimated_microdollars, Some(0));
    assert_eq!(success.outcome, AttemptOutcome::Success);
    // The resend is admitted against the whole cap because the 401 retained nothing.
    assert_eq!(
        ledger.admissions[1].remaining_microdollars,
        Some(upper + upper / 2)
    );
}

#[tokio::test]
async fn rate_limits_leave_the_global_guard_unspent() {
    let upper = quote_upper().await;
    let server = MockHttpServer::start(|_, _| {
        let mut r = MockResp::json(429, json!({"error": {"message": "slow down"}}));
        r.headers.push(("retry-after-ms".into(), "1".into()));
        r
    });
    let (sink, ledger) = sink();
    let client = openai(
        &server.base_url,
        sink,
        BudgetGuardInterceptor::new(Some(upper * 5)),
    );
    let ctx = CallContext::pinned("ep", MODEL);
    for _ in 0..5 {
        let err = client.chat(&ctx, request()).await.unwrap_err();
        assert!(matches!(err, LlmError::RateLimited { .. }), "{err:?}");
    }
    let sent = server.requests.lock().unwrap().len();
    assert!(sent >= 5);
    settled(&ledger, sent).await;
    assert_eq!(client.budget().unwrap().spent_microdollars(), 0);
    assert_eq!(client.budget().unwrap().reserved_microdollars(), 0);
    for r in &ledger.lock().unwrap().receipts {
        assert_eq!(r.measurement, Measurement::NotBilled);
        assert_eq!(r.retained_microdollars, Some(0));
    }
}

#[tokio::test]
async fn server_errors_and_dropped_connections_keep_the_conservative_hold() {
    let upper = quote_upper().await;
    for status in [500, 502, 504, 408] {
        let server = MockHttpServer::start(move |_, _| MockResp::json(status, json!({})));
        let (sink, ledger) = sink();
        let client = openai(&server.base_url, sink, BudgetGuardInterceptor::new(None));
        let ctx = CallContext::pinned("ep", MODEL).with_retries(false);
        client.chat(&ctx, request()).await.unwrap_err();
        settled(&ledger, 1).await;
        let r = ledger.lock().unwrap().receipts[0].clone();
        assert_eq!(r.measurement, Measurement::Unknown, "status {status}");
        assert_eq!(r.retained_microdollars, Some(upper), "status {status}");
    }

    // Nothing listens on the port: the request may or may not have left the machine.
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    let (sink, ledger) = sink();
    let client = openai(&base, sink, BudgetGuardInterceptor::new(None));
    let ctx = CallContext::pinned("ep", MODEL).with_retries(false);
    client.chat(&ctx, request()).await.unwrap_err();
    settled(&ledger, 1).await;
    let r = ledger.lock().unwrap().receipts[0].clone();
    assert_eq!(r.measurement, Measurement::Unknown);
    assert_eq!(r.retained_microdollars, Some(upper));
}

#[tokio::test]
async fn an_encoding_error_before_send_is_never_dispatched() {
    let server = MockHttpServer::start(|_, _| MockResp::json(200, ok_body()));
    let (sink, ledger) = sink();
    let client = openai(&server.base_url, sink, BudgetGuardInterceptor::new(None));
    let mcp = serde_json::from_value(json!({"server_label": "x", "server_url": "https://x.test"}))
        .unwrap();
    let err = client
        .chat(
            &CallContext::pinned("ep", MODEL),
            request().with_mcp_server(mcp),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    settled(&ledger, 1).await;
    let r = ledger.lock().unwrap().receipts[0].clone();
    assert_eq!(r.measurement, Measurement::NeverDispatched);
    assert_eq!(r.retained_microdollars, Some(0));
    assert!(server.requests.lock().unwrap().is_empty());
    assert_eq!(client.budget().unwrap().spent_microdollars(), 0);
}

/// Fetches a token through `HttpTransport` while signing, like the GCP and Azure signers.
struct TokenSigner {
    transport: HttpTransport,
    url: String,
    policy: TrustedHostPolicy,
}

impl AuthSigner for TokenSigner {
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }
    fn signs_body(&self) -> bool {
        false
    }
    fn sign_request<'a>(
        &'a self,
        _req: &'a mut http::Request<Vec<u8>>,
        _refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let ctx = CallContext::pinned("token", "adc");
            self.transport
                .send_json(
                    &ctx,
                    &NoAuthSigner::localhost(),
                    "token",
                    None,
                    &self.url,
                    http::Method::POST,
                    &[],
                    None,
                )
                .await?;
            Ok(())
        })
    }
}

fn token_client(server: &MockHttpServer, sink: AttemptSink, cap: u64) -> Client {
    let signer = TokenSigner {
        transport: HttpTransport::new(TransportConfig::default()).unwrap(),
        url: format!("{}/token", server.base_url),
        policy: TrustedHostPolicy::localhost_only(),
    };
    Client::builder()
        .with_attempt_sink(sink)
        .with_interceptor(BudgetGuardInterceptor::new(Some(cap)))
        .with_openai_chat("ep", &server.base_url, Arc::new(signer))
        .unwrap()
        .build()
}

#[tokio::test]
async fn a_rejected_token_request_does_not_take_over_the_attempt() {
    let upper = quote_upper().await;
    let server = MockHttpServer::start(|_, _| {
        let mut r = MockResp::json(401, json!({"error": "invalid_client"}));
        r.headers
            .push(("x-request-id".into(), "token-request".into()));
        r
    });
    let (sink, ledger) = sink();
    let client = token_client(&server, sink, upper * 10);
    let ctx = CallContext::pinned("ep", MODEL)
        .with_request_id("owner")
        .with_budget_cap_microdollars(upper * 3);
    let err = client.chat(&ctx, request()).await.unwrap_err();
    assert!(matches!(err, LlmError::AuthExpired { .. }), "{err:?}");
    settled(&ledger, 1).await;
    let ledger = ledger.lock().unwrap();
    let targets: Vec<_> = server
        .requests
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.target.clone())
        .collect();
    assert!(targets.iter().all(|t| t == "/token"), "{targets:?}");
    assert_eq!(ledger.admissions.len(), 1);
    assert_eq!(ledger.receipts.len(), 1);
    let r = &ledger.receipts[0];
    assert_eq!(r.quote.request_id, "owner");
    assert_eq!(r.measurement, Measurement::NeverDispatched);
    assert_eq!(r.provider_request_id, None);
    assert_eq!(client.budget().unwrap().spent_microdollars(), 0);
}

#[tokio::test]
async fn a_token_response_does_not_label_the_chat_attempt() {
    let server = MockHttpServer::start(|req, _| {
        if req.target == "/token" {
            let mut r = MockResp::json(200, json!({"access_token": "t"}));
            r.headers
                .push(("x-request-id".into(), "token-request".into()));
            r
        } else {
            MockResp::json(200, ok_body())
        }
    });
    let (sink, ledger) = sink();
    let client = token_client(&server, sink, u64::MAX);
    client
        .chat(&CallContext::pinned("ep", MODEL), request())
        .await
        .unwrap();
    settled(&ledger, 1).await;
    let ledger = ledger.lock().unwrap();
    assert_eq!(ledger.admissions.len(), 1);
    assert_eq!(ledger.receipts.len(), 1);
    assert_eq!(ledger.receipts[0].outcome, AttemptOutcome::Success);
    assert_eq!(ledger.receipts[0].provider_request_id, None);
}

/// A custom adapter that answers with token counts and no price.
struct Counted(Usage);

impl Default for Counted {
    fn default() -> Self {
        let mut usage = Usage::default();
        usage.input_tokens = 2;
        usage.output_tokens = 10;
        usage.reported = true;
        Self(usage)
    }
}

impl ChatModel for Counted {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }
    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let mut resp = ChatResponse::new(Message::assistant("x"), FinishReason::Stop);
            resp.usage = self.0.clone();
            resp.meta = ResponseMeta::default();
            resp.meta.resolved_model = req.model;
            Ok(resp)
        })
    }
    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<
        'a,
        Result<
            connectllm_core::BoxStream<'static, Result<connectllm_core::StreamEvent, LlmError>>,
            LlmError,
        >,
    > {
        Box::pin(async { Err(LlmError::invalid_request("unary only")) })
    }
}

/// The receipt estimate prices the mode the provider reports it ran in, so a Priority call is
/// not estimated at the Standard rate.
#[tokio::test]
async fn receipt_estimates_price_the_reported_service_tier() {
    let mut estimates = Vec::new();
    for tier in [None, Some("priority")] {
        let server = MockHttpServer::start(move |_, _| {
            let mut body = ok_body();
            body["usage"] = json!({"prompt_tokens": 1_000_000, "completion_tokens": 100_000});
            if let Some(tier) = tier {
                body["service_tier"] = json!(tier);
            }
            MockResp::json(200, body)
        });
        let (sink, ledger) = sink();
        let client = openai(&server.base_url, sink, BudgetGuardInterceptor::new(None));
        let resp = client
            .chat(&CallContext::pinned("ep", MODEL), request())
            .await
            .unwrap();
        settled(&ledger, 1).await;
        let r = ledger.lock().unwrap().receipts[0].clone();
        assert_eq!(r.usage.service_tier.as_deref(), tier);
        assert_eq!(r.estimated_microdollars, resp.usage.cost_microdollars);
        estimates.push(r.estimated_microdollars.unwrap());
    }
    assert_eq!(estimates[1], estimates[0] * 2);
}

#[tokio::test]
async fn a_nested_clients_catalog_cost_does_not_confirm_the_bill() {
    let inner = Client::builder()
        .register_endpoint(
            EndpointEntry::custom("ep", "test").with_chat(Arc::new(Counted::default())),
        )
        .build();
    let (sink, ledger) = sink();
    let outer = Client::builder()
        .with_attempt_sink(sink)
        .register_endpoint(EndpointEntry::custom("ep", "test").with_chat(Arc::new(inner)))
        .build();
    let resp = outer
        .chat(&CallContext::pinned("ep", MODEL), request())
        .await
        .unwrap();
    // The inner client prices the call from its catalog.
    assert!(resp.usage.cost_microdollars.is_some());
    settled(&ledger, 1).await;
    let r = ledger.lock().unwrap().receipts[0].clone();
    assert_eq!(r.outcome, AttemptOutcome::Success);
    assert_ne!(r.measurement, Measurement::Confirmed);
    assert!(r.retained_microdollars >= r.provider_microdollars);
}

#[cfg(feature = "vcr")]
#[tokio::test]
async fn replaying_a_stream_cut_short_still_emits_its_receipt() {
    use connectllm_engine::vcr::{VcrInterceptor, VcrMode};
    use futures_util::StreamExt;
    let dir = common::TempDirGuard::new("vcr_truncated");
    let ctx = CallContext::pinned("ep", MODEL);
    let req = request();
    let key = VcrInterceptor::cassette_key("chat_stream", &ctx, &req).unwrap();
    let cassette = json!({
        "kind": "chat_stream",
        "request_hash": key,
        "events": [
            {"event": "message_start", "endpoint": "ep", "model": MODEL, "provider_request_id": "recorded"},
            {"event": "text_delta", "block_index": 0, "text": "partial"},
            {"event": "usage_update", "usage": {"reported": true, "input_tokens": 3, "output_tokens": 4}}
        ]
    });
    std::fs::write(
        dir.path().join(format!("{key}.json")),
        serde_json::to_vec(&cassette).unwrap(),
    )
    .unwrap();
    let (sink, ledger) = sink();
    let client = Client::builder()
        .with_attempt_sink(sink)
        .register_endpoint(
            EndpointEntry::custom("ep", "test").with_chat(Arc::new(Counted::default())),
        )
        .with_interceptor(VcrInterceptor::new(dir.path(), VcrMode::Replay))
        .build();
    let items: Vec<_> = client.chat_stream(&ctx, req).await.unwrap().collect().await;
    assert!(items.last().unwrap().is_err());
    settled(&ledger, 1).await;
    let ledger = ledger.lock().unwrap();
    assert!(ledger.admissions.is_empty());
    let r = &ledger.receipts[0];
    assert_eq!(r.outcome, AttemptOutcome::Replay);
    assert_eq!(r.retained_microdollars, Some(0));
    assert_eq!(r.provider_request_id.as_deref(), Some("recorded"));
    assert_eq!(
        (r.quote.endpoint.as_str(), r.quote.model.as_str()),
        ("ep", MODEL)
    );
    assert_eq!((r.usage.input_tokens, r.usage.output_tokens), (3, 4));
}

#[cfg(feature = "anthropic")]
mod refusal_fallbacks {
    use super::*;
    use connectllm_core::{FallbackModel, RefusalFallbacks};

    const FABLE: &str = "claude-fable-5-2";

    /// The documented response when Claude Fable declines and Claude Opus 4.8 answers.
    fn served_by_opus() -> serde_json::Value {
        json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-4-8",
            "content": [
                {"type": "fallback", "from": {"model": FABLE}, "to": {"model": "claude-opus-4-8"},
                 "trigger": {"type": "refusal", "category": "cyber"}},
                {"type": "text", "text": "Hi!"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 412, "output_tokens": 264, "iterations": [
                {"type": "message", "model": FABLE, "input_tokens": 535, "output_tokens": 0},
                {"type": "fallback_message", "model": "claude-opus-4-8",
                 "input_tokens": 412, "output_tokens": 264}
            ]}
        })
    }

    fn ask(fallbacks: bool) -> ChatRequest {
        let req = ChatRequest::new(FABLE, vec![Message::user("hi")]).with_max_output_tokens(100);
        if fallbacks {
            req.with_refusal_fallbacks(RefusalFallbacks::Models(vec![FallbackModel::new(
                "claude-opus-4-8",
            )]))
        } else {
            req
        }
    }

    fn client(base: &str, sink: AttemptSink, guard: BudgetGuardInterceptor) -> Client {
        Client::builder()
            .with_attempt_sink(sink)
            .with_interceptor(guard)
            .with_anthropic("ep", base, Arc::new(NoAuthSigner::localhost()))
            .unwrap()
            .build()
    }

    async fn upper(fallbacks: bool) -> u64 {
        let server = MockHttpServer::start(|_, _| MockResp::json(200, served_by_opus()));
        let (sink, ledger) = sink();
        let client = client(&server.base_url, sink, BudgetGuardInterceptor::new(None));
        client
            .chat(&CallContext::pinned("ep", FABLE), ask(fallbacks))
            .await
            .unwrap();
        let upper = ledger.lock().unwrap().admissions[0].upper_microdollars;
        upper.expect("the catalog prices Claude Fable")
    }

    #[tokio::test]
    async fn each_attempt_is_billed_at_the_model_that_ran_it() {
        let server = MockHttpServer::start(|_, _| MockResp::json(200, served_by_opus()));
        let (sink, ledger) = sink();
        let client = client(&server.base_url, sink, BudgetGuardInterceptor::new(None));
        let resp = client
            .chat(&CallContext::pinned("ep", FABLE), ask(true))
            .await
            .unwrap();
        // Fable's declined attempt at $8 in, Opus 4.8's answer at $5 in and $25 out.
        let billed = 535 * 8 + 412 * 5 + 264 * 25;
        assert!(resp.meta.served_by_fallback);
        assert_eq!(resp.usage.cost_microdollars, Some(billed));
        settled(&ledger, 1).await;
        let ledger = ledger.lock().unwrap();
        let receipt = &ledger.receipts[0];
        assert_eq!(receipt.usage.iterations.len(), 2);
        assert_eq!(receipt.estimated_microdollars, Some(billed));
        assert_eq!(receipt.retained_microdollars, Some(billed));

        let sent = server.requests.lock().unwrap()[0].clone();
        assert_eq!(
            sent.headers.get("anthropic-beta").map(String::as_str),
            Some("server-side-fallback-2026-07-01")
        );
        assert_eq!(
            sent.json()["fallbacks"],
            json!([{"model": "claude-opus-4-8"}])
        );
    }

    #[tokio::test]
    async fn unlisted_iteration_uses_the_operator_rate_on_response_and_receipt() {
        const ALTERNATE: &str = "claude-private-deployment";
        let server = MockHttpServer::start(|_, _| {
            let mut reply = served_by_opus();
            reply["model"] = json!(ALTERNATE);
            reply["content"][0]["to"]["model"] = json!(ALTERNATE);
            reply["usage"]["iterations"][1]["model"] = json!(ALTERNATE);
            MockResp::json(200, reply)
        });
        let (sink, ledger) = sink();
        let guard = BudgetGuardInterceptor::new(None)
            .with_fallback_price(connectllm_core::ModelPricing::new(10_000_000, 50_000_000));
        let client = client(&server.base_url, sink, guard);
        let request =
            ask(false).with_refusal_fallbacks(RefusalFallbacks::Models(vec![FallbackModel::new(
                ALTERNATE,
            )]));
        let response = client
            .chat(&CallContext::pinned("ep", FABLE), request)
            .await
            .unwrap();
        let billed = 535 * 8 + 412 * 10 + 264 * 50;
        assert_eq!(response.usage.cost_microdollars, Some(billed));
        settled(&ledger, 1).await;
        let ledger = ledger.lock().unwrap();
        assert_eq!(ledger.receipts[0].estimated_microdollars, Some(billed));
        assert_eq!(ledger.receipts[0].retained_microdollars, Some(billed));
    }

    #[tokio::test]
    async fn a_fallback_chain_reserves_for_every_attempt() {
        let single = upper(false).await;
        assert_eq!(upper(true).await, single * 2);

        // A cap that covers one attempt but not two refuses the call before sending.
        let server = MockHttpServer::start(|_, _| MockResp::json(200, served_by_opus()));
        let (sink, _ledger) = sink();
        let client = client(&server.base_url, sink, BudgetGuardInterceptor::new(None));
        let ctx = CallContext::pinned("ep", FABLE).with_budget_cap_microdollars(single + 1);
        let err = client.chat(&ctx, ask(true)).await.unwrap_err();
        assert!(matches!(err, LlmError::QuotaExceeded { .. }), "{err:?}");
        assert!(server.requests.lock().unwrap().is_empty());
        client.chat(&ctx, ask(false)).await.unwrap();
    }
}

async fn check_receipt(model: &str, usage: Usage) {
    let (sink, ledger) = sink();
    let client = Client::builder()
        .with_attempt_sink(sink)
        .register_endpoint(
            EndpointEntry::custom("ep", "test").with_chat(Arc::new(Counted(usage.clone()))),
        )
        .build();
    let response = client
        .chat(
            &CallContext::pinned("ep", model),
            ChatRequest::new(model, vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    settled(&ledger, 1).await;
    let ledger = ledger.lock().unwrap();
    let receipt = &ledger.receipts[0];
    assert_eq!(receipt.usage, usage);
    assert!(response.usage.cost_microdollars.is_some());
    assert_eq!(
        receipt.retained_microdollars,
        response.usage.cost_microdollars
    );
}

#[tokio::test]
async fn receipts_keep_tool_fees() {
    let mut usage = Counted::default().0;
    usage.server_tool_calls.insert("web_search".into(), 1);
    check_receipt("claude-opus-5-5", usage).await;
}

#[tokio::test]
async fn receipts_keep_cache_write_lifetimes() {
    let mut usage = Counted::default().0;
    usage.input_tokens = 1000;
    usage.cache_write_tokens = Some(1000);
    usage.cache_write_30m_tokens = Some(200);
    usage.cache_write_12h_tokens = Some(800);
    check_receipt("gpt-6.2-sol", usage).await;
}

#[tokio::test]
async fn stream_timing_includes_header_delay() {
    use connectllm_core::StreamEvent;
    use futures_util::StreamExt;
    let server = MockHttpServer::start(|_, _| {
        std::thread::sleep(Duration::from_millis(80));
        MockResp::text(200,"text/event-stream",b"data: {\"model\":\"gpt-5.4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_vec())
    });
    let client = Client::builder()
        .with_openai_chat("ep", &server.base_url, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .build();

    let mut s = client
        .chat_stream(
            &CallContext::pinned("ep", "gpt-5.4"),
            ChatRequest::new("gpt-5.4", vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    while let Some(e) = s.next().await {
        if let StreamEvent::MessageEnd { meta, .. } = e.unwrap() {
            assert!(meta.ttft_ms.unwrap() >= 80);
            assert!(meta.total_latency_ms >= 80);
            return;
        }
    }
    panic!("missing end");
}
