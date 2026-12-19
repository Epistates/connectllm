//! Contract checks for a provider adapter. Use an offline fixture for deterministic assertions.
use connectllm_core::{
    CallContext, ChatModel, ChatRequest, ChatResponse, ContentBlock, FinishReason, LlmError,
    StreamAccumulator, StreamEvent, Usage,
};
use futures_util::StreamExt;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

/// A loopback fixture serving scripted HTTP replies in order. Dropping it aborts the listener.
pub struct Fixture {
    url: String,
    task: tokio::task::JoinHandle<()>,
    queue: Arc<Mutex<VecDeque<Reply>>>,
    requests: Arc<Mutex<Vec<serde_json::Value>>>,
}
/// HTTP status, MIME type and fixture body.
pub type Reply = (u16, &'static str, String);
impl Fixture {
    /// Serve one POST endpoint. Never forwards a request.
    pub async fn start(
        path: &str,
        replies: impl IntoIterator<Item = Reply>,
    ) -> std::io::Result<Self> {
        use axum::{
            Json, Router,
            http::{StatusCode, header},
            routing::post,
        };
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
        let url = format!("http://{}", listener.local_addr()?);
        let queue = Arc::new(Mutex::new(replies.into_iter().collect::<VecDeque<_>>()));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let pending = queue.clone();
        let received = requests.clone();
        let app = Router::new().route(
            path,
            post(move |Json(body): Json<serde_json::Value>| {
                received.lock().unwrap().push(body);
                let (status, mime, body) = pending.lock().unwrap().pop_front().unwrap_or((
                    500,
                    "text/plain",
                    "unexpected request".into(),
                ));
                async move {
                    (
                        StatusCode::from_u16(status).unwrap(),
                        [(header::CONTENT_TYPE, mime)],
                        body,
                    )
                }
            }),
        );
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(Self {
            url,
            task,
            queue,
            requests,
        })
    }
    /// HTTP origin without a trailing slash.
    pub fn url(&self) -> &str {
        &self.url
    }
    /// Assert all replies were consumed and no unexpected calls were made.
    pub fn verify(&self, expected_calls: usize) -> Vec<serde_json::Value> {
        assert!(
            self.queue.lock().unwrap().is_empty(),
            "unused fixture responses"
        );
        let requests = self.requests.lock().unwrap();
        assert_eq!(
            requests.len(),
            expected_calls,
            "unexpected provider call count"
        );
        requests.clone()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        self.task.abort()
    }
}

/// Direct adapter checks. Run these before wrapping the adapter in retry or stream middleware.
pub struct ProviderConformance<'a> {
    model: &'a dyn ChatModel,
    ctx: CallContext,
}
impl<'a> ProviderConformance<'a> {
    /// Bind to the adapter under test. Disable SDK retries for fixture checks.
    pub fn new(model: &'a dyn ChatModel, ctx: CallContext) -> Self {
        Self {
            model,
            ctx: ctx.with_retries(false),
        }
    }
    /// Validate the unary reply against known content and token counts.
    pub async fn check_chat(
        &self,
        request: ChatRequest,
        text: &str,
        input: u64,
        output: u64,
    ) -> ChatResponse {
        let reply = bounded(self.model.chat(&self.ctx, request))
            .await
            .expect("unary chat");
        assert_eq!(reply.text(), text);
        check_usage(&reply.usage, input, output);
        reply
    }
    /// Require exactly one successful terminal event and assemble ordered blocks.
    pub async fn check_streaming(&self, request: ChatRequest) -> ChatResponse {
        bounded(async {
            let mut stream = self
                .model
                .chat_stream(&self.ctx, request)
                .await
                .expect("open stream");
            let mut accumulator = StreamAccumulator::new();
            let mut ended = false;
            while let Some(event) = stream.next().await {
                assert!(!ended, "event after MessageEnd");
                let event = event.expect("stream error");
                ended = matches!(event, StreamEvent::MessageEnd { .. });
                accumulator.push(&event);
            }
            assert!(ended, "stream truncated without terminal event");
            accumulator
                .try_finish()
                .expect("assemble streamed tool arguments")
        })
        .await
    }
    /// Require a truncated or failed fixture to report exactly one error and no success terminal.
    pub async fn check_failed_stream(&self, request: ChatRequest) -> LlmError {
        bounded(async {
            let mut stream = self
                .model
                .chat_stream(&self.ctx, request)
                .await
                .expect("open stream");
            while let Some(event) = stream.next().await {
                match event {
                    Err(e) => {
                        assert!(stream.next().await.is_none(), "event after error");
                        return e;
                    }
                    Ok(StreamEvent::MessageEnd { .. }) => panic!("unexpected success terminal"),
                    _ => {}
                }
            }
            panic!("missing stream error")
        })
        .await
    }
    /// Require a cancelled call to stop before dispatch. Check the fixture count as well.
    pub async fn check_cancellation(&self, request: ChatRequest) {
        let ctx = self.ctx.clone().with_cancel(Default::default());
        ctx.cancel.cancel();
        assert!(matches!(
            bounded(self.model.chat(&ctx, request)).await,
            Err(LlmError::Cancelled)
        ));
    }
    /// Check one failure's retry classification.
    pub async fn check_error(
        &self,
        request: ChatRequest,
        expected: connectllm_core::ErrorDisposition,
    ) {
        let error = bounded(self.model.chat(&self.ctx, request))
            .await
            .expect_err("expected rejection");
        assert_eq!(error.disposition(), expected);
    }
}
async fn bounded<T>(f: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), f)
        .await
        .expect("adapter did not finish within 10s")
}
/// Compare normalized token totals and ensure cache and reasoning counts fit.
pub fn check_usage(usage: &Usage, input: u64, output: u64) {
    assert_eq!((usage.input_tokens, usage.output_tokens), (input, output));
    assert!(
        usage
            .cached_input_tokens
            .unwrap_or(0)
            .saturating_add(usage.cache_write_tokens.unwrap_or(0))
            <= input
    );
    assert!(usage.reasoning_tokens.unwrap_or(0) <= output);
}
/// Verify a tool call reconstructed from streamed argument fragments.
pub fn check_tool(reply: &ChatResponse, id: &str, name: &str, args: &serde_json::Value) {
    assert_eq!(reply.finish_reason, FinishReason::ToolCalls);
    assert!(reply.message.content.iter().any(
        |b| matches!(b,ContentBlock::ToolUse{id:i,name:n,input,..} if i==id&&n==name&&input==args)
    ));
}
