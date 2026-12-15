//! Integration with the `tower` ecosystem (cargo feature `tower`).

use connectllm_core::{BoxFuture, CallContext, ChatModel, ChatRequest, ChatResponse, LlmError};
use std::sync::Arc;
use std::task::{Context, Poll};
use tower::Service;

/// A `tower::Service` over any [`ChatModel`], including [`Client`](crate::Client).
///
/// The request is a `(CallContext, ChatRequest)` pair and the response a unary
/// [`ChatResponse`]. It is always ready; apply backpressure with tower layers or the client's
/// concurrency limit. Cloning is cheap.
#[derive(Clone)]
pub struct TowerChatService {
    inner: Arc<dyn ChatModel>,
}

impl TowerChatService {
    /// Wraps `inner`; each call runs `inner.chat`.
    pub fn new(inner: Arc<dyn ChatModel>) -> Self {
        Self { inner }
    }
}

impl Service<(CallContext, ChatRequest)> for TowerChatService {
    type Response = ChatResponse;
    type Error = LlmError;
    type Future = BoxFuture<'static, Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, (ctx, req): (CallContext, ChatRequest)) -> Self::Future {
        let inner = self.inner.clone();
        Box::pin(async move { inner.chat(&ctx, req).await })
    }
}
