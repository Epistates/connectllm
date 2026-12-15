use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, FinishReason,
    LlmError, Message, ModelCapabilities, ResponseMeta, StreamEvent, Usage, WireProtocol,
};
use connectllm_engine::vcr::{VcrInterceptor, VcrMode};
use connectllm_engine::{Client, EndpointEntry};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

struct FixedChat;

impl ChatModel for FixedChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            Ok({
                let mut resp = ChatResponse::new(Message::assistant("live"), FinishReason::Stop);
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 1;
                    usage.output_tokens = 1;
                    usage.cost_microdollars = Some(10);
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = "mock".into();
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
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn record_mode_returns_the_response_when_the_cassette_cannot_be_written() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    // A regular file where the cassette directory should be makes every write fail.
    let blocker = std::env::temp_dir().join(format!("connectllm_vcr_blocker_{nonce}"));
    std::fs::write(&blocker, b"not a directory").unwrap();

    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("mock", WireProtocol::OpenAiChat).with_chat(Arc::new(FixedChat)),
        )
        .with_interceptor(VcrInterceptor::new(
            blocker.join("cassettes"),
            VcrMode::Record,
        ))
        .build();
    let ctx = CallContext::pinned("mock", "m1");
    let resp = client
        .chat(&ctx, ChatRequest::new("m1", vec![Message::user("hi")]))
        .await
        .expect("a failed cassette write must not fail the call");
    assert_eq!(resp.text(), "live");
    let _ = std::fs::remove_file(&blocker);
}
