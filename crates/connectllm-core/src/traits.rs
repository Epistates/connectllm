use crate::{
    BackgroundEvent, BackgroundResponse, BatchCapabilities, BatchJob, BatchRowOutcome,
    BatchSubmitRequest, CallContext, ChatRequest, ChatResponse, DiscoveredModel, EmbeddingRequest,
    EmbeddingResponse, LlmError, LocalModelInstance, ModelCapabilities, RawHttpRequest,
    RawHttpResponse, RerankRequest, RerankResponse, StreamEvent, TokenCountRequest,
    TokenCountResponse,
};
use bytes::Bytes;
use futures_core::Stream;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;

/// A boxed, `Send` future, so the traits in this crate stay object-safe (`dyn ChatModel`).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
/// A boxed, `Send` stream, used for streamed chat events, batch results and raw response bodies.
pub type BoxStream<'a, T> = Pin<Box<dyn Stream<Item = T> + Send + 'a>>;

/// Chat completion over one endpoint, implemented by each protocol adapter.
///
/// Every method takes the call's [`CallContext`]; implementations should stop early when its
/// cancellation token fires.
pub trait ChatModel: Send + Sync {
    /// What this endpoint supports for `model`, or `None` when the adapter knows nothing about
    /// it.
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities>;

    /// Sends `req` and waits for the complete response.
    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>>;

    /// Sends `req` and returns its response as a stream of [`StreamEvent`]s.
    ///
    /// The outer future fails if the request cannot be sent or is rejected before streaming
    /// starts. A successful stream ends with exactly one
    /// [`StreamEvent::MessageEnd`] or one error. A stream cut off before its terminal event ends
    /// with [`LlmError::Transient`] rather than a made-up finish. Fold the events with
    /// [`StreamAccumulator`](crate::StreamAccumulator) to get a [`ChatResponse`].
    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>;
}

/// Text embedding over one endpoint.
pub trait EmbeddingModel: Send + Sync {
    /// Embeds every input in `req`, returning one vector per input in the same order.
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>>;
}

/// A provider's asynchronous batch API: submit many chat requests as one job, poll it, and
/// read its per-row results.
pub trait BatchModel: Send + Sync {
    /// What the batch API accepts for `model`.
    fn batch_capabilities(&self, model: &str) -> BatchCapabilities;

    /// Submits a batch job and returns it in its first reported state.
    fn submit_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>>;

    /// The current state and row counts of job `job_id`.
    fn batch_status<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>>;

    /// Asks the provider to cancel job `job_id` and returns the job as it stands afterwards,
    /// usually [`BatchState::Cancelling`](crate::BatchState::Cancelling).
    fn cancel_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>>;

    /// Streams the outcome of every row of job `job_id`, one [`BatchRowOutcome`] per item,
    /// keyed by its `custom_id`. Rows may arrive in any order.
    fn stream_batch_results<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>;
}

/// A provider's background responses (OpenAI Responses `background: true`): submit a chat
/// request that runs on the provider after the call returns, then poll, cancel or stream it.
pub trait BackgroundModel: Send + Sync {
    /// Submits `req` (whose [`background`](ChatRequest::background) options apply) and
    /// returns the response in its first reported state, usually queued.
    fn submit_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>>;

    /// Submits `req` with streaming and returns the response as created, with its events.
    fn submit_background_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BackgroundStream, LlmError>>;

    /// The current state of response `id`, with its answer once it has stopped.
    fn retrieve_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>>;

    /// Asks the provider to cancel response `id` and returns it as it stands afterwards.
    fn cancel_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>>;

    /// Streams the events of response `id` after the provider event numbered
    /// `starting_after`, or from the start when `None`.
    fn resume_background_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
        starting_after: Option<u64>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BackgroundEvent, LlmError>>, LlmError>>;
}

/// A background response submitted with streaming: the response as created and its events.
/// The events end with [`StreamEvent::MessageEnd`] or an error; when they stop early the
/// response keeps running on the provider.
pub struct BackgroundStream {
    pub response: BackgroundResponse,
    pub events: BoxStream<'static, Result<BackgroundEvent, LlmError>>,
}

impl std::fmt::Debug for BackgroundStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackgroundStream")
            .field("response", &self.response)
            .finish_non_exhaustive()
    }
}

/// Document reranking over one endpoint.
pub trait RerankModel: Send + Sync {
    /// Scores the documents in `req` against its query. Results keep the provider's order
    /// (usually best first) and name each document by its index in the request.
    fn rerank<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RerankRequest,
    ) -> BoxFuture<'a, Result<RerankResponse, LlmError>>;
}

/// Counting the tokens a request would use, without running it.
pub trait TokenCountModel: Send + Sync {
    /// Counts the input tokens of `req` with the model's own tokenizer or the provider's
    /// counting endpoint.
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>>;
}

/// Loading and unloading models on a local runtime (Ollama, LM Studio, llama.cpp, vLLM).
pub trait ModelLifecycle: Send + Sync {
    /// The models the runtime has available, with whether each is loaded and its resource use.
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>>;

    /// Loads `model` into memory. `context_window` asks for a context length in tokens where
    /// the runtime lets the caller choose one; `None` keeps the runtime's default.
    fn load_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
        context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>>;

    /// Unloads `model`, freeing its memory.
    fn unload_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>>;
}

/// Live model enumeration contract implemented by cloud and local protocol adapters.
pub trait ModelDiscovery: Send + Sync {
    /// The models the endpoint offers right now, as reported by its model-listing API.
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>>;
}

/// A raw HTTP response whose body arrives as a stream of chunks.
pub struct RawHttpStreamResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response headers as name and value pairs, in the order received.
    pub headers: Vec<(String, String)>,
    /// The body, chunk by chunk as it arrives.
    pub stream: BoxStream<'static, Result<Bytes, LlmError>>,
}

impl std::fmt::Debug for RawHttpStreamResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawHttpStreamResponse")
            .field("status", &self.status)
            .field("headers", &self.headers)
            .field("stream", &"<BoxStream>")
            .finish()
    }
}

/// Sends a hand-built HTTP request to an endpoint through its signer and host policy.
///
/// The escape hatch for provider APIs the IR does not model: the request still gets the
/// endpoint's base URL, authentication and [`TrustedHostPolicy`](crate::TrustedHostPolicy)
/// check.
pub trait RawTransport: Send + Sync {
    /// Sends `req` and reads the whole response body.
    fn send_raw<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>>;

    /// Sends `req` and returns the response body as a stream. Like
    /// [`send_raw`](Self::send_raw), a non-2xx status is a response, not an error: its status,
    /// headers and (bounded) body are returned as the stream's one chunk. The default
    /// implementation fails with [`LlmError::UnsupportedCapability`].
    fn send_raw_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        Box::pin(async {
            Err(LlmError::unsupported(
                "send_raw_stream".to_string(),
                "raw_transport".to_string(),
                "default".to_string(),
            ))
        })
    }
}

/// Moves batch JSONL files between local disk and the object storage a provider's batch API
/// reads from and writes to (S3 for Bedrock, GCS for Vertex AI).
///
/// Batch adapters that need staged input take one, so neither this crate nor the engine's
/// core depends on a cloud storage SDK.
pub trait BlobStager: Send + Sync {
    /// Uploads the JSONL file at `local_path` and returns its storage URI (for example
    /// `s3://bucket/key`). `target_hint` names the upload; batch adapters pass the batch's
    /// idempotency key.
    fn stage_jsonl<'a>(
        &'a self,
        ctx: &'a CallContext,
        local_path: &'a Path,
        target_hint: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>>;

    /// Downloads the JSONL object at `uri`, as returned by a provider's batch output, to
    /// `local_dest`.
    fn download_jsonl<'a>(
        &'a self,
        ctx: &'a CallContext,
        uri: &'a str,
        local_dest: &'a Path,
    ) -> BoxFuture<'a, Result<(), LlmError>>;

    /// The URIs of the JSONL objects that make up a provider's batch output at `uri`, in the
    /// order to read them: `uri` itself when it names a `.jsonl` or `.jsonl.out` object, else
    /// every such object under the directory `uri`, in key order.
    ///
    /// Batch adapters list the output and then [`read_object`](Self::read_object) one shard at a
    /// time, so result rows stream while later shards are still unread. The default fails with
    /// [`LlmError::UnsupportedCapability`], and adapters then fall back to
    /// [`download_jsonl`](Self::download_jsonl).
    fn list_jsonl<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _uri: &'a str,
    ) -> BoxFuture<'a, Result<Vec<String>, LlmError>> {
        Box::pin(async {
            Err(LlmError::unsupported(
                "list_jsonl".to_string(),
                "blob_stager".to_string(),
                "default".to_string(),
            ))
        })
    }

    /// Streams the bytes of the object at `uri`. Batch adapters read shards and small provider
    /// files (such as a Bedrock job manifest) with it. The default fails with
    /// [`LlmError::UnsupportedCapability`].
    fn read_object<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _uri: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<Bytes, LlmError>>, LlmError>> {
        Box::pin(async {
            Err(LlmError::unsupported(
                "read_object".to_string(),
                "blob_stager".to_string(),
                "default".to_string(),
            ))
        })
    }
}
