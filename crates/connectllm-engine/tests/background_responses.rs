//! OpenAI background responses through the client: what is sent, how the response is polled,
//! cancelled and resumed, and that its cost is held from submission and settled only when the
//! client sees it stop, at the completion window's price.
#![cfg(feature = "openai")]

mod common;
use common::{MockHttpServer, MockResp};
use connectllm_core::{
    AttemptOutcome, AttemptQuote, AttemptReceipt, BackgroundOptions, BackgroundState, CallContext,
    ChatRequest, CompletionWindow, FinishReason, LlmError, Measurement, Message, StreamEvent,
};
use connectllm_engine::Client;
use connectllm_engine::accounting::{AttemptEvent, AttemptSink};
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::interceptor::BudgetGuardInterceptor;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Discounted windows are offered on this model; $1 in and $5 out per million tokens.
const MODEL: &str = "gpt-6.1-terra";
const ID: &str = "resp_bg";

fn request() -> ChatRequest {
    ChatRequest::new(MODEL, vec![Message::user("Summarize the archive.")])
        .with_max_output_tokens(1_000)
}

/// A response object in `status`, with usage when it has stopped.
fn response(status: &str) -> Value {
    let mut body = json!({
        "id": ID, "object": "response", "model": MODEL, "status": status, "output": [],
        "background": true,
    });
    if !matches!(status, "queued" | "in_progress") {
        body["service_tier"] = json!("default");
        body["output"] = json!([{"type": "message", "id": "msg_1", "role": "assistant",
            "content": [{"type": "output_text", "text": "Done."}]}]);
        // 200K in and 100K out: $0.20 + $0.50 at Standard.
        body["usage"] = json!({"input_tokens": 200_000, "output_tokens": 100_000});
    }
    body
}

#[derive(Default)]
struct Ledger {
    admissions: Vec<AttemptQuote>,
    receipts: Vec<AttemptReceipt>,
}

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

/// Waits for the worker to have read `n` receipts, then gives it time to read any more.
async fn receipts(ledger: &Mutex<Ledger>, n: usize) -> Vec<AttemptReceipt> {
    for _ in 0..200 {
        if ledger.lock().unwrap().receipts.len() >= n {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    ledger.lock().unwrap().receipts.clone()
}

fn client(base: &str, sink: Option<AttemptSink>, guard: BudgetGuardInterceptor) -> Client {
    let builder = Client::builder().with_interceptor(guard);
    let builder = match sink {
        Some(sink) => builder.with_attempt_sink(sink),
        None => builder,
    };
    builder
        .with_openai_responses("ep", base, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .build()
}

fn ctx() -> CallContext {
    CallContext::pinned("ep", MODEL)
}

#[tokio::test]
async fn an_8h_response_is_held_until_retrieved_done_and_billed_at_the_window_price() {
    let server = MockHttpServer::start(|req, idx| match (req.method.as_str(), idx) {
        ("POST", _) => MockResp::json(200, response("queued")),
        (_, 1) => MockResp::json(200, response("in_progress")),
        _ => MockResp::json(200, response("completed")),
    });
    let (sink, ledger) = sink();
    let guard = BudgetGuardInterceptor::new(None);
    let client = client(&server.base_url, Some(sink), guard.clone());
    let req = request().with_background(
        BackgroundOptions::new()
            .with_completion_window(CompletionWindow::EightHours)
            .with_continuation_id("task-7"),
    );

    let submitted = client.submit_background(&ctx(), req).await.unwrap();
    assert_eq!(submitted.id, ID);
    assert_eq!(submitted.endpoint, "ep");
    assert_eq!(submitted.state, BackgroundState::Queued);
    assert_eq!(
        submitted.completion_window,
        Some(CompletionWindow::EightHours)
    );
    assert!(submitted.response.is_none());
    let sent = server.requests.lock().unwrap()[0].clone();
    assert_eq!(sent.target, "/responses");
    let body = sent.json();
    assert_eq!(body["background"], true);
    assert_eq!(
        body["background_options"],
        json!({"completion_window": "8h", "continuation_id": "task-7"})
    );
    assert!(body.get("stream").is_none_or(|s| s == false));

    // Queued: the hold stands and no receipt is sent.
    assert!(receipts(&ledger, 1).await.is_empty());
    let upper = ledger.lock().unwrap().admissions[0]
        .upper_microdollars
        .unwrap();
    assert!(upper > 0);
    assert_eq!(guard.reserved_microdollars(), upper);

    let running = client.retrieve_background(&ctx(), "ep", ID).await.unwrap();
    assert_eq!(running.state, BackgroundState::InProgress);
    assert!(receipts(&ledger, 1).await.is_empty());
    assert_eq!(guard.reserved_microdollars(), upper);

    let done = client.retrieve_background(&ctx(), "ep", ID).await.unwrap();
    assert_eq!(done.state, BackgroundState::Completed);
    let answer = done.response.unwrap();
    assert_eq!(answer.text(), "Done.");
    assert_eq!(answer.usage.completion_window.as_deref(), Some("8h"));
    // $0.70 at Standard, 40% off.
    assert_eq!(answer.usage.cost_microdollars, Some(420_000));
    let settled = receipts(&ledger, 1).await;
    let [receipt] = &settled[..] else {
        panic!("expected one receipt, got {settled:?}")
    };
    assert_eq!(receipt.outcome, AttemptOutcome::Success);
    assert_eq!(receipt.estimated_microdollars, Some(420_000));
    assert_eq!(receipt.retained_microdollars, Some(420_000));
    assert_eq!(guard.reserved_microdollars(), 0);
    assert_eq!(guard.spent_microdollars(), 420_000);

    // Seeing it again settles nothing more.
    client.retrieve_background(&ctx(), "ep", ID).await.unwrap();
    assert_eq!(receipts(&ledger, 2).await.len(), 1);
    assert_eq!(guard.spent_microdollars(), 420_000);
    let targets: Vec<String> = server
        .requests
        .lock()
        .unwrap()
        .iter()
        .map(|r| format!("{} {}", r.method, r.target))
        .collect();
    assert_eq!(
        targets,
        [
            "POST /responses",
            "GET /responses/resp_bg",
            "GET /responses/resp_bg",
            "GET /responses/resp_bg"
        ]
    );
}

#[tokio::test]
async fn without_attempt_accounting_the_budget_hold_settles_when_cancelled() {
    let server = MockHttpServer::start(|req, _| {
        if req.target.ends_with("/cancel") {
            let mut body = response("cancelled");
            body["usage"] = json!({"input_tokens": 200_000, "output_tokens": 0});
            MockResp::json(200, body)
        } else {
            MockResp::json(200, response("queued"))
        }
    });
    let guard = BudgetGuardInterceptor::new(Some(10_000_000));
    let client = client(&server.base_url, None, guard.clone());
    let submitted = client
        .submit_background(&ctx(), request().with_background(BackgroundOptions::new()))
        .await
        .unwrap();
    assert_eq!(submitted.completion_window, Some(CompletionWindow::Soonest));
    assert!(
        server.requests.lock().unwrap()[0]
            .json()
            .get("background_options")
            .is_none()
    );
    let held = guard.reserved_microdollars();
    assert!(held > 0);
    assert_eq!(guard.spent_microdollars(), 0);

    let cancelled = client.cancel_background(&ctx(), "ep", ID).await.unwrap();
    assert_eq!(cancelled.state, BackgroundState::Cancelled);
    assert_eq!(
        cancelled.response.unwrap().finish_reason,
        FinishReason::Cancelled
    );
    assert_eq!(
        server.requests.lock().unwrap()[1].target,
        "/responses/resp_bg/cancel"
    );
    // The 200K input tokens it read, at Standard.
    assert_eq!(guard.reserved_microdollars(), 0);
    assert_eq!(guard.spent_microdollars(), 200_000);
}

#[tokio::test]
async fn a_response_never_seen_to_stop_keeps_its_hold_until_the_client_is_dropped() {
    let server = MockHttpServer::start(|_, _| MockResp::json(200, response("queued")));
    let (sink, ledger) = sink();
    let client = client(
        &server.base_url,
        Some(sink),
        BudgetGuardInterceptor::new(None),
    );
    let ctx = ctx();
    client
        .submit_background(&ctx, request().with_background(BackgroundOptions::new()))
        .await
        .unwrap();
    // The submitting call's cancellation does not end the response's attempt.
    ctx.cancel.cancel();
    assert!(receipts(&ledger, 1).await.is_empty());
    let upper = ledger.lock().unwrap().admissions[0].upper_microdollars;
    drop(client);
    let settled = receipts(&ledger, 1).await;
    let [receipt] = &settled[..] else {
        panic!("expected one receipt, got {settled:?}")
    };
    assert_eq!(receipt.outcome, AttemptOutcome::Dropped);
    assert_eq!(receipt.measurement, Measurement::Unknown);
    assert_eq!(receipt.retained_microdollars, upper);
}

fn sse(frames: &[Value]) -> MockResp {
    let body: String = frames.iter().map(|f| format!("data: {f}\n\n")).collect();
    MockResp::text(200, "text/event-stream", body)
}

#[tokio::test]
async fn a_cut_stream_resumes_after_its_last_sequence_number_and_settles_at_the_end() {
    let server = MockHttpServer::start(|req, _| {
        if req.method == "POST" {
            sse(&[
                json!({"type": "response.created", "sequence_number": 0,
                       "response": response("queued")}),
                json!({"type": "response.in_progress", "sequence_number": 1,
                       "response": response("in_progress")}),
                json!({"type": "response.output_item.added", "sequence_number": 2,
                       "output_index": 0, "item": {"type": "message", "id": "msg_1",
                       "role": "assistant", "content": []}}),
                json!({"type": "response.output_text.delta", "sequence_number": 3,
                       "item_id": "msg_1", "output_index": 0, "content_index": 0,
                       "delta": "Do"}),
                // A keepalive's number counts connections, not resume positions.
                json!({"type": "keepalive", "sequence_number": 4}),
            ])
        } else {
            sse(&[
                json!({"type": "response.output_text.delta", "sequence_number": 5,
                       "item_id": "msg_1", "output_index": 0, "content_index": 0,
                       "delta": "ne."}),
                json!({"type": "response.completed", "sequence_number": 6,
                       "response": response("completed")}),
            ])
        }
    });
    let (sink, ledger) = sink();
    let guard = BudgetGuardInterceptor::new(None);
    let client = client(&server.base_url, Some(sink), guard.clone());
    let req = request().with_background(BackgroundOptions::new());
    let mut stream = client.submit_background_stream(&ctx(), req).await.unwrap();
    assert_eq!(stream.response.id, ID);
    assert_eq!(stream.response.endpoint, "ep");
    let sent = server.requests.lock().unwrap()[0].json();
    assert_eq!(
        (sent["background"].clone(), sent["stream"].clone()),
        (json!(true), json!(true))
    );

    let mut last = None;
    let mut cut = None;
    while let Some(item) = stream.events.next().await {
        match item {
            Ok(ev) => last = ev.sequence_number.or(last),
            Err(err) => cut = Some(err),
        }
    }
    assert_eq!(last, Some(3));
    assert!(matches!(cut, Some(LlmError::Transient { .. })), "{cut:?}");
    // The response is still running upstream: nothing is settled.
    assert!(receipts(&ledger, 1).await.is_empty());
    assert!(guard.reserved_microdollars() > 0);

    let mut resumed = client
        .resume_background_stream(&ctx(), "ep", ID, last)
        .await
        .unwrap();
    let mut events = Vec::new();
    while let Some(item) = resumed.next().await {
        events.push(item.unwrap());
    }
    assert_eq!(
        server.requests.lock().unwrap()[1].target,
        "/responses/resp_bg?stream=true&starting_after=3"
    );
    assert!(matches!(events[0].event, StreamEvent::MessageStart { .. }));
    let numbers: Vec<Option<u64>> = events.iter().map(|e| e.sequence_number).collect();
    assert_eq!(numbers, [None, Some(5), Some(6)]);
    let StreamEvent::MessageEnd { usage, .. } = &events.last().unwrap().event else {
        panic!("no MessageEnd in {events:?}")
    };
    assert_eq!(usage.cost_microdollars, Some(700_000));
    let settled = receipts(&ledger, 1).await;
    assert_eq!(settled.len(), 1, "{settled:?}");
    assert_eq!(settled[0].outcome, AttemptOutcome::Success);
    assert_eq!(guard.reserved_microdollars(), 0);
    assert_eq!(guard.spent_microdollars(), 700_000);
}

#[tokio::test]
async fn requests_that_cannot_run_in_the_background_fail_before_anything_is_sent() {
    let server = MockHttpServer::start(|_, _| MockResp::json(200, response("queued")));
    let client = Client::builder()
        .with_openai_responses("ep", &server.base_url, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .with_openai_chat(
            "chat",
            &server.base_url,
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();
    let background = request().with_background(BackgroundOptions::new());
    let eight_hours = BackgroundOptions::new().with_completion_window(CompletionWindow::EightHours);

    let err = client.chat(&ctx(), background.clone()).await.unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    let err = match client.chat_stream(&ctx(), background.clone()).await {
        Err(err) => err,
        Ok(_) => panic!("a background chat stream was accepted"),
    };
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");

    let err = client
        .submit_background(&CallContext::pinned("chat", MODEL), background.clone())
        .await
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );

    let err = match client
        .submit_background_stream(&ctx(), request().with_background(eight_hours.clone()))
        .await
    {
        Err(err) => err,
        Ok(_) => panic!("an 8h window was streamed"),
    };
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    let mut flex = request().with_background(eight_hours);
    flex.service_tier = Some("flex".into());
    let err = client.submit_background(&ctx(), flex).await.unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");

    let err = client
        .retrieve_background(&ctx(), "ep", "../models")
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    assert!(server.requests.lock().unwrap().is_empty());
}
