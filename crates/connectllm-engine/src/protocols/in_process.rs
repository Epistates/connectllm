//! In-process inference engines plugged into the client without HTTP.

use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, DiscoveredModel,
    LlmError, LocalModelInstance, ModelCapabilities, ModelDiscovery, ModelLifecycle, StreamEvent,
};
use std::sync::Arc;

/// An inference engine that runs inside this process (for example `mistral.rs` or `llama-cpp`
/// bindings) and plugs into [`crate::Client`] without HTTP.
///
/// The engine's dependencies stay in the crate that implements this trait. Wrap the backend in
/// an [`InProcessModelAdapter`], or register it with `ClientBuilder::with_in_process`, which
/// marks the endpoint as local. No host policy or transport applies: requests never leave the
/// process.
pub trait InProcessBackend: Send + Sync {
    /// The capabilities of `model`, or `None` when the backend does not serve it.
    fn model_capabilities(&self, model: &str) -> Option<ModelCapabilities>;
    /// Runs one non-streaming chat request to completion.
    ///
    /// Implementations should stop work and return `LlmError::Cancelled` once `ctx.cancel`
    /// fires.
    fn infer<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>>;
    /// Starts a streaming chat request and returns its event stream.
    ///
    /// The stream should start with `StreamEvent::MessageStart` and end with
    /// `StreamEvent::MessageEnd`, as the HTTP adapters' streams do.
    fn infer_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>;
    /// The models the backend has available, with their load state.
    fn instances<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>>;
    /// Loads `model` into memory, with a context window of `context_window` tokens when given
    /// (the backend's default otherwise).
    fn load<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
        context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>>;
    /// Unloads `model` and frees its memory.
    fn unload<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>>;
}

/// Exposes an [`InProcessBackend`] as a chat model, a local model lifecycle and a model
/// discovery source.
///
/// Every call is forwarded to the backend unchanged; discovery reports the backend's
/// [`instances`](InProcessBackend::instances) as discovered models.
#[derive(Clone)]
pub struct InProcessModelAdapter {
    backend: Arc<dyn InProcessBackend>,
}

impl InProcessModelAdapter {
    /// Wraps `backend`.
    pub fn new(backend: Arc<dyn InProcessBackend>) -> Self {
        Self { backend }
    }
}

impl ChatModel for InProcessModelAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.backend.model_capabilities(model)
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        self.backend.infer(ctx, req)
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        self.backend.infer_stream(ctx, req)
    }
}

impl ModelLifecycle for InProcessModelAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        self.backend.instances(ctx)
    }

    fn load_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
        context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        self.backend.load(ctx, model, context_window)
    }

    fn unload_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        self.backend.unload(ctx, model)
    }
}

impl ModelDiscovery for InProcessModelAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            let instances = ModelLifecycle::list_models(self, ctx).await?;
            Ok(instances
                .into_iter()
                .map(DiscoveredModel::from_local)
                .collect())
        })
    }
}
