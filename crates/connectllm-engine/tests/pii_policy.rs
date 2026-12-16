use connectllm_core::{
    BatchCapabilities, BatchInput, BatchItem, BatchJob, BatchModel, BatchRowOutcome, BatchState,
    BatchSubmitRequest, BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse,
    ContentBlock, FinishReason, LlmError, McpServerConfig, Message, ModelCapabilities,
    ReasoningBlock, ResponseMeta, Role, SmartStrategy, StreamEvent, ToolDefinition, WireProtocol,
};
use connectllm_engine::pii::{PiiKind, PiiPolicy, PiiScanner};
use connectllm_engine::{Client, EndpointEntry};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct OkChat;

impl ChatModel for OkChat {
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
                let mut resp = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
                resp.meta = {
                    let mut meta = ResponseMeta::default();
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

struct CountingBatch {
    submits: AtomicUsize,
    zdr_compatible: bool,
}

impl BatchModel for CountingBatch {
    fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
        let mut caps = BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = true;
        caps.zdr_compatible = self.zdr_compatible;
        caps
    }

    fn submit_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            self.submits.fetch_add(1, Ordering::SeqCst);
            Ok({
                let mut job = BatchJob::new("job", "x", BatchState::InProgress);
                job.total = 1;
                job
            })
        })
    }

    fn batch_status<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn cancel_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }

    fn stream_batch_results<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>
    {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

fn blocking_client() -> Client {
    Client::builder()
        .register_endpoint(
            EndpointEntry::new("cloud", WireProtocol::OpenAiChat).with_chat(Arc::new(OkChat)),
        )
        .with_pii_policy(PiiPolicy::Block)
        .build()
}

async fn assert_blocked(req: ChatRequest) {
    let ctx = CallContext::pinned("cloud", "m");
    let err = blocking_client().chat(&ctx, req).await.unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }), "{err:?}");
}

#[tokio::test]
async fn pii_outside_text_blocks_is_caught() {
    let secret = "key sk-proj-AbCdEf0123456789xyzXYZ";

    let tool_call = Message::new(
        Role::Assistant,
        vec![ContentBlock::ToolUse {
            id: "c1".into(),
            name: "send".into(),
            input: serde_json::json!({"to": "alice@example.com"}),
            provider_item_id: None,
            extra: Default::default(),
        }],
    );
    assert_blocked(ChatRequest::new("m", vec![Message::user("hi"), tool_call])).await;

    let reasoning = Message::new(
        Role::Assistant,
        vec![ContentBlock::Reasoning(ReasoningBlock::text(
            "the SSN is 123-45-6789",
        ))],
    );
    assert_blocked(ChatRequest::new("m", vec![Message::user("hi"), reasoning])).await;

    let document = Message::new(
        Role::User,
        vec![ContentBlock::Media {
            extra: Default::default(),
            kind: connectllm_core::MediaKind::Document,
            source: connectllm_core::MediaSource::Bytes {
                mime_type: "text/plain".into(),
                data: bytes::Bytes::from_static(b"card 4111 1111 1111 1111"),
            },
            detail: None,
            cache_control: None,
        }],
    );
    assert_blocked(ChatRequest::new("m", vec![document])).await;

    let mut with_tool = ChatRequest::new("m", vec![Message::user("hi")]);
    with_tool.tools.push({
        let mut tool = ToolDefinition::new("lookup", serde_json::json!({"type": "object"}));
        tool.description = Some(secret.into());
        tool
    });
    assert_blocked(with_tool).await;

    let mut with_extra = ChatRequest::new("m", vec![Message::user("hi")]);
    with_extra.extra_params.insert(
        "user".into(),
        serde_json::json!({"email": "bob@corp.example.org"}),
    );
    assert_blocked(with_extra).await;

    let mut with_mcp = ChatRequest::new("m", vec![Message::user("hi")]);
    with_mcp.mcp_servers.push(
        McpServerConfig::new("crm", "https://crm.example.com/mcp")
            .with_header("x-user", "carol@example.com"),
    );
    assert_blocked(with_mcp).await;
}

#[test]
fn binary_media_is_not_scanned() {
    let image = Message::new(
        Role::User,
        vec![ContentBlock::Media {
            extra: Default::default(),
            kind: connectllm_core::MediaKind::Image,
            source: connectllm_core::MediaSource::Bytes {
                mime_type: "image/png".into(),
                data: bytes::Bytes::from_static(b"123-45-6789"),
            },
            detail: None,
            cache_control: None,
        }],
    );
    assert!(PiiScanner::scan_request(&ChatRequest::new("m", vec![image])).is_empty());
    assert_eq!(
        PiiScanner::scan_json(&serde_json::json!({"a": ["x", {"b": "123-45-6789"}]})),
        vec![PiiKind::Ssn]
    );
}

fn batch_with(text: &str) -> BatchSubmitRequest {
    BatchSubmitRequest::new(
        "m",
        BatchInput::Inline {
            items: vec![BatchItem {
                custom_id: "r1".into(),
                request: ChatRequest::new("m", vec![Message::user(text)]),
            }],
        },
        "k",
    )
}

#[tokio::test]
async fn submit_batch_applies_the_pii_policy() {
    let batch = Arc::new(CountingBatch {
        submits: AtomicUsize::new(0),
        zdr_compatible: true,
    });
    let entry = EndpointEntry::new("cloud", WireProtocol::OpenAiChat).with_batch(batch.clone());
    let ctx = CallContext::pinned("cloud", "m");

    let blocking = Client::builder()
        .register_endpoint(entry.clone())
        .with_pii_policy(PiiPolicy::Block)
        .build();
    let err = blocking
        .submit_batch(&ctx, batch_with("SSN 123-45-6789"))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }), "{err:?}");

    let pinning = Client::builder()
        .register_endpoint(entry)
        .with_pii_policy(PiiPolicy::PinToLocalOnly)
        .build();
    let err = pinning
        .submit_batch(&ctx, batch_with("mail dave@example.com"))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }), "{err:?}");
    assert_eq!(batch.submits.load(Ordering::SeqCst), 0);

    pinning
        .submit_batch(&ctx, batch_with("nothing sensitive"))
        .await
        .unwrap();
    assert_eq!(batch.submits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn smart_batch_zdr_uses_endpoint_flags() {
    // This endpoint claims ZDR-compatible batch capabilities but is not a ZDR endpoint.
    let non_zdr = Arc::new(CountingBatch {
        submits: AtomicUsize::new(0),
        zdr_compatible: true,
    });
    let zdr = Arc::new(CountingBatch {
        submits: AtomicUsize::new(0),
        zdr_compatible: true,
    });
    let client = Client::builder()
        .register_endpoint(
            EndpointEntry::new("a-cloud", WireProtocol::OpenAiChat).with_batch(non_zdr.clone()),
        )
        .register_endpoint(
            EndpointEntry::new("b-zdr", WireProtocol::BedrockConverse)
                .with_batch(zdr.clone())
                .with_zdr(true),
        )
        .build();
    let ctx = CallContext::smart(SmartStrategy::Cheapest).with_require_zdr(true);
    client.submit_batch(&ctx, batch_with("hi")).await.unwrap();
    assert_eq!(non_zdr.submits.load(Ordering::SeqCst), 0);
    assert_eq!(zdr.submits.load(Ordering::SeqCst), 1);
}
