use crate::accounting::{Attempt, AttemptSink};
#[cfg(any(feature = "openai", feature = "bedrock"))]
use crate::auth::BearerAuthSigner;
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
use crate::auth::HeaderAuthSigner;
#[cfg(feature = "local")]
use crate::auth::NoAuthSigner;
#[cfg(feature = "batch")]
use crate::batch::LocalBatchSpool;
use crate::catalog::{Catalog, CatalogModelEntry};
#[cfg(feature = "vertex")]
use crate::cloud_auth::GcpAdcTokenSource;
#[cfg(feature = "bedrock")]
use crate::cloud_auth::{AwsSigV4Signer, DefaultAwsCredentials};
use crate::crypto::sha256;
use crate::ewma::{EwmaTracker, VirtualRoute, parse_virtual_route};
use crate::interceptor::{
    BudgetGuardInterceptor, BudgetQuote, CallPrice, CancellationInterceptor,
    ConcurrencyLimitInterceptor, DEFAULT_RESERVED_OUTPUT_TOKENS, Interceptor, Next, Reservation,
    RetryInterceptor, note_upstream_attempt,
};
use crate::pii::{PiiKind, PiiPolicy, PiiScanner};
#[cfg(feature = "anthropic")]
use crate::protocols::AnthropicAdapter;
#[cfg(feature = "gemini")]
use crate::protocols::GeminiAdapter;
#[cfg(feature = "gemini-interactions")]
use crate::protocols::GeminiInteractionsAdapter;
#[cfg(feature = "openai")]
use crate::protocols::OpenResponsesAdapter;
#[cfg(feature = "vertex")]
use crate::protocols::VertexAdapter;
#[cfg(feature = "bedrock")]
use crate::protocols::{BedrockConverseAdapter, BedrockInvokeAdapter};
use crate::protocols::{HttpRerankAdapter, InProcessBackend, InProcessModelAdapter};
#[cfg(feature = "local")]
use crate::protocols::{LlamaCppLifecycle, LmStudioLifecycle, OllamaLifecycle, VllmLifecycle};
#[cfg(any(feature = "openai", feature = "local"))]
use crate::protocols::{MaxTokensField, OpenAiChatAdapter};
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
use crate::provider::{Provider, ProviderWire};
use crate::transport::{HttpTransport, TransportConfig};
#[cfg(feature = "vcr")]
use crate::vcr::VcrInterceptor;
#[cfg(any(feature = "bedrock", feature = "vertex"))]
use connectllm_core::BlobStager;
#[cfg(feature = "local")]
use connectllm_core::ResponseFormat;
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use connectllm_core::SecretString;
#[cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock",
    feature = "local"
))]
use connectllm_core::TrustedHostPolicy;
use connectllm_core::{
    AttemptOutcome, AuthSigner, BackgroundEvent, BackgroundModel, BackgroundResponse,
    BackgroundState, BackgroundStream, BatchCapabilities, BatchInput, BatchItem, BatchJob,
    BatchModel, BatchRowOutcome, BatchSubmitRequest, BoxFuture, BoxStream, CallContext,
    CapabilityLevel, ChatModel, ChatRequest, ChatResponse, CompletionWindow, ContentBlock,
    DiscoveredModel, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, ErrorDisposition,
    ErrorProvenance, LlmError, LocalModelInstance, ModelCapabilities, ModelDiscovery,
    ModelLifecycle, RawHttpRequest, RawHttpResponse, RawHttpStreamResponse, RawTransport,
    RerankModel, RerankRequest, RerankResponse, ResponseMeta, RoutingPolicy, SmartStrategy,
    StreamEvent, TokenCountInput, TokenCountModel, TokenCountRequest, TokenCountResponse,
    ToolResultContent, Usage, WireProtocol,
};
use futures_util::StreamExt;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;

/// When smart routing treats a local endpoint as ready under
/// [`SmartStrategy::LocalFirst`]. A ready local endpoint is tried first, then remote
/// endpoints, then local endpoints that are not ready.
///
/// The default allows a queue of up to 8 requests and requires the model to be loaded.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LocalRoutingThresholds {
    /// Most requests the runtime may report queued for the model; a runtime that reports no
    /// queue depth counts as 0.
    pub max_queue_depth: u32,
    /// Whether the model must already be loaded in memory. When `false`, a listed but
    /// unloaded model counts as ready and the runtime loads it on first use.
    pub require_loaded: bool,
}

impl LocalRoutingThresholds {
    /// Sets [`max_queue_depth`](Self::max_queue_depth).
    #[must_use]
    pub fn with_max_queue_depth(mut self, max_queue_depth: u32) -> Self {
        self.max_queue_depth = max_queue_depth;
        self
    }

    /// Sets [`require_loaded`](Self::require_loaded).
    #[must_use]
    pub fn with_require_loaded(mut self, require_loaded: bool) -> Self {
        self.require_loaded = require_loaded;
        self
    }
}

impl Default for LocalRoutingThresholds {
    fn default() -> Self {
        Self {
            max_queue_depth: 8,
            require_loaded: true,
        }
    }
}

/// One registered endpoint: an id, the wire protocol it speaks, the capabilities it serves,
/// and its routing flags.
///
/// The `ClientBuilder::with_*` methods build these for the built-in providers. Build one
/// yourself with [`EndpointEntry::new`] or [`EndpointEntry::custom`] and the `with_*`
/// methods, then add it with [`ClientBuilder::register_endpoint`]. A capability left as
/// `None` makes calls of that kind to this endpoint fail with
/// [`LlmError::UnsupportedCapability`], and smart routing skips the endpoint for them.
#[derive(Clone)]
#[non_exhaustive]
pub struct EndpointEntry {
    /// The endpoint id, unique within a client. Pinned routing and fallback chains name it.
    pub id: String,
    /// The wire protocol. Smart routing uses it to decide which model families the endpoint
    /// serves when it cannot list its models.
    pub protocol: WireProtocol,
    /// Deployment-specific automatic prompt cache hints.
    pub prompt_cache: crate::PromptCache,
    /// Nonempty for a deployment with an explicit inventory.
    pub declared_models: BTreeMap<String, ModelCapabilities>,
    /// A label for a [`WireProtocol::Custom`] endpoint's protocol. Only informational.
    pub custom_protocol: Option<String>,
    /// Chat completions, unary and streaming.
    pub chat: Option<Arc<dyn ChatModel>>,
    /// Text embeddings.
    pub embeddings: Option<Arc<dyn EmbeddingModel>>,
    /// Batch submission, status, cancellation and results.
    pub batch: Option<Arc<dyn BatchModel>>,
    /// Background responses: submission, retrieval, cancellation and resumable streams.
    pub background: Option<Arc<dyn BackgroundModel>>,
    /// Document reranking.
    pub rerank: Option<Arc<dyn RerankModel>>,
    /// Loading, unloading and listing models on a local runtime.
    pub lifecycle: Option<Arc<dyn ModelLifecycle>>,
    /// Listing the models the endpoint serves.
    pub discovery: Option<Arc<dyn ModelDiscovery>>,
    /// Token counting.
    pub token_count: Option<Arc<dyn TokenCountModel>>,
    /// Pass-through HTTP to the provider's own API.
    pub raw: Option<Arc<dyn RawTransport>>,
    /// Operator assertion of zero data retention. Required by `require_zdr` and `:zdr`,
    /// including for endpoints explicitly marked local.
    pub zdr: bool,
    /// Whether this deployment is inside the operator-approved local boundary.
    /// Retention and billing are independent flags.
    pub local: bool,
    /// Explicit billing override. Defaults to free for local endpoints.
    pub billable: Option<bool>,
    /// Chat is a built-in adapter that sends every provider request through the HTTP
    /// transport, so attempt accounting can see exactly what was sent.
    chat_via_transport: bool,
    /// The inference geography every call here is billed in, when the endpoint's host fixes
    /// it (OpenAI's regional processing hosts, such as `eu.api.openai.com`). It selects the
    /// catalog's `geo:` multiplier for calls that do not name a geography themselves.
    pub(crate) billing_geo: Option<String>,
    /// The same for [`background`](Self::background).
    background_via_transport: bool,
}

impl EndpointEntry {
    /// Validate constraints declared by a deployment manifest before dispatch.
    /// Undeclared endpoints keep their adapter's normal validation.
    pub fn check_declared_chat(
        &self,
        model: &str,
        req: &ChatRequest,
        stream: bool,
    ) -> Result<(), LlmError> {
        use connectllm_core::{CapabilityLevel::Unsupported, ResponseFormat};
        if self.declared_models.is_empty() {
            return Ok(());
        }
        let caps = self
            .declared_models
            .get(model)
            .ok_or_else(|| LlmError::unsupported("declared model", &self.id, model))?;
        let why = if stream && caps.streaming == Unsupported {
            Some("streaming")
        } else if (!req.tools.is_empty() || req.tool_choice.is_some()) && caps.tools == Unsupported
        {
            Some("tools")
        } else if matches!(req.response_format, Some(ResponseFormat::JsonSchema { .. }))
            && caps.json_schema == Unsupported
        {
            Some("structured output")
        } else if req
            .max_output_tokens
            .is_some_and(|n| caps.max_output_tokens > 0 && u64::from(n) > caps.max_output_tokens)
        {
            Some("requested output allowance")
        } else {
            None
        };
        if let Some(feature) = why {
            return Err(LlmError::unsupported(feature, &self.id, model));
        }
        Ok(())
    }

    /// An entry with no capabilities, not ZDR and not local.
    pub fn new(id: impl Into<String>, protocol: WireProtocol) -> Self {
        Self {
            id: id.into(),
            protocol,
            custom_protocol: None,
            declared_models: Default::default(),
            prompt_cache: match protocol {
                WireProtocol::AnthropicMessages
                | WireProtocol::BedrockConverse
                | WireProtocol::BedrockInvoke => crate::PromptCache::Breakpoint,
                _ => crate::PromptCache::Implicit,
            },
            chat: None,
            embeddings: None,
            batch: None,
            background: None,
            rerank: None,
            lifecycle: None,
            discovery: None,
            token_count: None,
            raw: None,
            zdr: false,
            local: false,
            billable: None,
            chat_via_transport: false,
            billing_geo: None,
            background_via_transport: false,
        }
    }

    /// Bills calls here as made in `geo` (see `billing_geo`).
    #[cfg(feature = "openai")]
    pub(crate) fn with_billing_geo(mut self, geo: Option<String>) -> Self {
        self.billing_geo = geo;
        self
    }

    /// Fills `usage`'s inference geography with the endpoint's billing geography when the
    /// provider did not report one.
    fn stamp_geo(&self, usage: &mut Usage) {
        if usage.inference_geo.is_none() {
            usage.inference_geo.clone_from(&self.billing_geo);
        }
    }

    /// Marks [`chat`](Self::chat) as a built-in transport-backed adapter.
    #[cfg_attr(
        not(any(
            feature = "openai",
            feature = "anthropic",
            feature = "gemini",
            feature = "bedrock",
            feature = "vertex"
        )),
        allow(dead_code)
    )]
    fn with_transport_chat(mut self) -> Self {
        self.chat_via_transport = true;
        self
    }

    /// The endpoint an OpenAI Responses adapter serves, with `compat` (Chat Completions at the
    /// same base URL) for embeddings. Batches run `/v1/responses` lines.
    #[cfg(feature = "openai")]
    fn open_responses(
        id: String,
        adapter: Arc<OpenResponsesAdapter>,
        compat: Arc<OpenAiChatAdapter>,
    ) -> Self {
        let entry = Self::new(id, WireProtocol::OpenResponses)
            .with_billing_geo(openai_residency_geo(&adapter.base_url))
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_embeddings(compat)
            .with_token_count(adapter.clone())
            .with_discovery(adapter.clone())
            .with_background(adapter.clone());
        let entry = Self {
            background_via_transport: true,
            ..entry
        };
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(adapter.clone());
        entry.with_raw(adapter)
    }

    #[cfg(feature = "openai")]
    /// Register a compatible Chat adapter with transport accounting and discovery.
    pub fn openai_chat(id: String, adapter: Arc<OpenAiChatAdapter>) -> Self {
        let entry = Self::new(id, WireProtocol::OpenAiChat)
            .with_billing_geo(openai_residency_geo(&adapter.base_url))
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_embeddings(adapter.clone())
            .with_discovery(adapter.clone());
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(adapter.clone());
        entry.with_raw(adapter)
    }

    #[cfg(feature = "anthropic")]
    fn anthropic(id: String, adapter: Arc<AnthropicAdapter>) -> Self {
        let entry = Self::new(id, WireProtocol::AnthropicMessages)
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_token_count(adapter.clone())
            .with_discovery(adapter.clone());
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(adapter.clone());
        entry.with_raw(adapter)
    }

    /// The endpoint a Gemini API adapter serves: chat, embeddings, token counting, discovery,
    /// pass-through and (with the `batch` feature) batch. Use it for an adapter built with
    /// [`GeminiAdapter::with_stream_resume`] or [`GeminiAdapter::with_max_continuations`];
    /// [`ClientBuilder::with_gemini`] builds one with the defaults.
    #[cfg(feature = "gemini")]
    pub fn gemini(id: String, adapter: Arc<GeminiAdapter>) -> Self {
        let entry = Self::new(id, WireProtocol::GeminiGenerate)
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_embeddings(adapter.clone())
            .with_token_count(adapter.clone())
            .with_discovery(adapter.clone());
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(adapter.clone());
        entry.with_raw(adapter)
    }

    /// Chat and background interactions through the Interactions API, with model listing
    /// from the Gemini API at the same base URL.
    #[cfg(feature = "gemini-interactions")]
    fn gemini_interactions(
        id: String,
        adapter: Arc<GeminiInteractionsAdapter>,
        models: Arc<GeminiAdapter>,
    ) -> Self {
        Self::new(id, WireProtocol::GeminiInteractions)
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_background(adapter.clone())
            .with_discovery(models)
            .with_raw(adapter)
    }

    #[cfg(feature = "bedrock")]
    fn bedrock(id: String, adapter: Arc<BedrockConverseAdapter>) -> Self {
        let entry = Self::new(id, WireProtocol::BedrockConverse)
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_embeddings(adapter.clone())
            .with_rerank(adapter.clone())
            .with_token_count(adapter.clone())
            .with_discovery(adapter.clone());
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(adapter.clone());
        entry.with_raw(adapter)
    }

    /// The endpoint a Bedrock InvokeModel adapter serves: Claude chat through InvokeModel, and
    /// everything else (embeddings, rerank, token counting, discovery, pass-through and, with
    /// the `batch` feature, batch) through the Converse adapter it wraps.
    #[cfg(feature = "bedrock")]
    fn bedrock_invoke(id: String, adapter: Arc<BedrockInvokeAdapter>) -> Self {
        let converse = adapter.converse().clone();
        let entry = Self::new(id, WireProtocol::BedrockInvoke)
            .with_chat(adapter)
            .with_transport_chat()
            .with_embeddings(converse.clone())
            .with_rerank(converse.clone())
            .with_token_count(converse.clone())
            .with_discovery(converse.clone());
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(converse.clone());
        entry.with_raw(converse)
    }

    /// The endpoint a Vertex AI adapter serves: chat, embeddings, token counting, discovery,
    /// pass-through and (with the `batch` feature) batch. Retention requires explicit configuration.
    #[cfg(feature = "vertex")]
    pub fn vertex(id: impl Into<String>, adapter: Arc<VertexAdapter>) -> Self {
        let entry = Self::new(id, WireProtocol::VertexGenerate)
            .with_chat(adapter.clone())
            .with_transport_chat()
            .with_embeddings(adapter.clone())
            .with_token_count(adapter.clone())
            .with_discovery(adapter.clone());
        #[cfg(feature = "batch")]
        let entry = entry.with_batch(adapter.clone());
        entry.with_raw(adapter)
    }

    /// A local runtime's lifecycle, discovery and pass-through, with locality derived from its URL.
    #[cfg(feature = "local")]
    fn local_runtime<L>(id: String, protocol: WireProtocol, local: bool, lifecycle: Arc<L>) -> Self
    where
        L: ModelLifecycle + ModelDiscovery + RawTransport + 'static,
    {
        Self::new(id, protocol)
            .with_lifecycle(lifecycle.clone())
            .with_discovery(lifecycle.clone())
            .with_raw(lifecycle)
            .with_local(local)
    }

    /// An entry for a [`WireProtocol::Custom`] endpoint, labelled `custom_protocol`.
    pub fn custom(id: impl Into<String>, custom_protocol: impl Into<String>) -> Self {
        Self::new(id, WireProtocol::Custom).with_custom_protocol(custom_protocol)
    }

    /// Sets the [`custom_protocol`](Self::custom_protocol) label.
    pub fn with_custom_protocol(mut self, name: impl Into<String>) -> Self {
        self.custom_protocol = Some(name.into());
        self
    }

    /// Serves chat through `chat`.
    pub fn with_chat(mut self, chat: Arc<dyn ChatModel>) -> Self {
        self.chat = Some(chat);
        self.chat_via_transport = false;
        self
    }

    /// Serves embeddings through `embeddings`.
    pub fn with_embeddings(mut self, embeddings: Arc<dyn EmbeddingModel>) -> Self {
        self.embeddings = Some(embeddings);
        self
    }

    /// Serves batch jobs through `batch`.
    pub fn with_batch(mut self, batch: Arc<dyn BatchModel>) -> Self {
        self.batch = Some(batch);
        self
    }

    /// Serves rerank through `rerank`.
    pub fn with_rerank(mut self, rerank: Arc<dyn RerankModel>) -> Self {
        self.rerank = Some(rerank);
        self
    }

    /// Manages local models through `lifecycle`. Model listing falls back to it when
    /// the entry has no [`discovery`](Self::discovery).
    pub fn with_lifecycle(mut self, lifecycle: Arc<dyn ModelLifecycle>) -> Self {
        self.lifecycle = Some(lifecycle);
        self
    }

    /// Lists served models through `discovery`.
    pub fn with_discovery(mut self, discovery: Arc<dyn ModelDiscovery>) -> Self {
        self.discovery = Some(discovery);
        self
    }

    /// Counts tokens through `token_count`.
    pub fn with_token_count(mut self, token_count: Arc<dyn TokenCountModel>) -> Self {
        self.token_count = Some(token_count);
        self
    }

    /// Serves background responses through `background`.
    pub fn with_background(mut self, background: Arc<dyn BackgroundModel>) -> Self {
        self.background = Some(background);
        self.background_via_transport = false;
        self
    }

    /// Serves pass-through HTTP through `raw`.
    pub fn with_raw(mut self, raw: Arc<dyn RawTransport>) -> Self {
        self.raw = Some(raw);
        self
    }

    /// Whether budget accounting should apply a provider price.
    pub fn billable(&self) -> bool {
        self.billable.unwrap_or(!self.local)
    }

    /// Overrides billing independently of the endpoint's location.
    pub fn with_billing(mut self, billable: bool) -> Self {
        self.billable = Some(billable);
        self
    }

    /// Sets the [`zdr`](Self::zdr) flag.
    pub fn with_zdr(mut self, zdr: bool) -> Self {
        self.zdr = zdr;
        self
    }

    /// Sets the [`local`](Self::local) flag. Setting it also sets `zdr`; clearing it leaves
    /// `zdr` as it was.
    pub fn with_local(mut self, local: bool) -> Self {
        self.local = local;
        if local {
            self.zdr = true;
        }
        self
    }
}

/// Reads the batch rows in a JSONL file of [`BatchItem`]s, skipping blank lines. A row without
/// a model takes `model`, the submission's, as the client sets it on inline rows.
pub(crate) async fn load_jsonl_items(path: &Path, model: &str) -> Result<Vec<BatchItem>, LlmError> {
    let mut reader = JsonlItemReader::open(path).await?;
    let mut items = vec![];
    while let Some(mut item) = reader.next_item().await? {
        if item.request.model.is_empty() {
            item.request.model = model.to_string();
        }
        items.push(item);
    }
    Ok(items)
}

/// A JSONL file in the system temp directory under a random name, removed when dropped.
pub(crate) struct TempJsonl(PathBuf);

impl TempJsonl {
    /// A fresh name, not yet created.
    pub(crate) fn path() -> Result<Self, LlmError> {
        let mut nonce = [0u8; 16];
        aws_lc_rs::rand::fill(&mut nonce)
            .map_err(|_| LlmError::transient("batch randomness unavailable"))?;
        Ok(Self(std::env::temp_dir().join(format!(
            "connectllm-{:x}.jsonl",
            u128::from_le_bytes(nonce)
        ))))
    }

    /// Creates the file, readable and writable only by this user, and opens it for writing.
    pub(crate) fn create() -> Result<(Self, tokio::fs::File), LlmError> {
        let temp = Self::path()?;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(&temp.0)
            .map_err(|e| LlmError::transient(format!("batch spool: {e}")))?;
        Ok((temp, tokio::fs::File::from_std(file)))
    }

    pub(crate) fn as_path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempJsonl {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Reads a JSONL file of [`BatchItem`]s one row at a time, skipping blank lines, so a batch file
/// is never held whole. Files over 256 MiB are rejected.
pub(crate) struct JsonlItemReader {
    file: tokio::fs::File,
    parser: crate::protocols::sse::JsonlParser,
    buf: Vec<u8>,
    bytes: usize,
    lines: std::collections::VecDeque<String>,
    eof: bool,
}

impl JsonlItemReader {
    pub(crate) async fn open(path: &Path) -> Result<Self, LlmError> {
        let file = tokio::fs::File::open(path).await.map_err(|err| {
            LlmError::invalid_request(format!(
                "failed opening batch JSONL `{}`: {err}",
                path.display()
            ))
        })?;
        Ok(Self {
            file,
            parser: crate::protocols::sse::JsonlParser::new(),
            buf: vec![0; 65536],
            bytes: 0,
            lines: std::collections::VecDeque::new(),
            eof: false,
        })
    }

    /// The next row, or `None` at the end of the file.
    pub(crate) async fn next_item(&mut self) -> Result<Option<BatchItem>, LlmError> {
        Ok(self.next_line().await?.map(|(_, item)| item))
    }

    /// The next row with the line it was read from, or `None` at the end of the file.
    pub(crate) async fn next_line(&mut self) -> Result<Option<(String, BatchItem)>, LlmError> {
        loop {
            if let Some(line) = self.lines.pop_front() {
                let item = serde_json::from_str(&line).map_err(|e| {
                    LlmError::invalid_request(format!("invalid BatchItem JSONL line: {e}"))
                })?;
                return Ok(Some((line, item)));
            }
            if self.eof {
                return Ok(None);
            }
            let n = self
                .file
                .read(&mut self.buf)
                .await
                .map_err(|e| LlmError::transient(e.to_string()))?;
            self.bytes = self.bytes.saturating_add(n);
            if self.bytes > 256 * 1024 * 1024 {
                return Err(LlmError::invalid_request(
                    "portable batch input exceeds 256 MiB",
                ));
            }
            if n == 0 {
                self.eof = true;
                self.lines.extend(self.parser.finish()?);
            } else {
                self.lines.extend(self.parser.push_bytes(&self.buf[..n])?);
            }
        }
    }
}

/// A batch's token totals for its budget quote: every row's prompt estimate and output cap,
/// and the number of rows without a cap, which are priced at the model's maximum output.
#[derive(Debug, Default, Clone, Copy)]
struct BatchTokens {
    input: u64,
    output: u64,
    uncapped_rows: u64,
}

impl BatchTokens {
    fn add(&mut self, req: &ChatRequest) {
        self.input = self.input.saturating_add(estimate_chat_tokens(req));
        match req.max_output_tokens {
            Some(cap) => self.output = self.output.saturating_add(u64::from(cap)),
            None => self.uncapped_rows += 1,
        }
    }
}

/// A batch JSONL file, read once row by row into a private snapshot that is what gets
/// submitted, so the rows that were scanned and priced are the rows sent even if the caller's
/// file changes meanwhile. Only the snapshot path and the totals below stay in memory.
struct BatchFile {
    snapshot: TempJsonl,
    /// The PII kinds found, when the policy scans.
    pii: Vec<PiiKind>,
    /// Every row had a nonempty custom ID, none repeated.
    ids_ok: bool,
    /// The distinct nonempty row models, at most two (two already mean a mismatch).
    models: Vec<String>,
    /// Some row has no model.
    unset_models: bool,
    tokens: BatchTokens,
}

impl BatchFile {
    async fn read(ctx: &CallContext, path: &Path, scan_pii: bool) -> Result<Self, LlmError> {
        use tokio::io::AsyncWriteExt;
        let mut reader = JsonlItemReader::open(path).await?;
        let (snapshot, file) = TempJsonl::create()?;
        let mut writer = tokio::io::BufWriter::new(file);
        let io = |e: std::io::Error| LlmError::transient(format!("batch snapshot: {e}"));
        let mut out = Self {
            snapshot,
            pii: Vec::new(),
            ids_ok: true,
            models: Vec::new(),
            unset_models: false,
            tokens: BatchTokens::default(),
        };
        let mut ids = std::collections::HashSet::new();
        while let Some((line, item)) = reader.next_line().await? {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            if scan_pii {
                for kind in PiiScanner::scan_request(&item.request) {
                    if !out.pii.contains(&kind) {
                        out.pii.push(kind);
                    }
                }
            }
            if out.ids_ok && (item.custom_id.is_empty() || !ids.insert(item.custom_id)) {
                out.ids_ok = false;
            }
            let model = item.request.model.as_str();
            if model.is_empty() {
                out.unset_models = true;
            } else if out.models.len() < 2 && !out.models.iter().any(|m| m == model) {
                out.models.push(model.to_string());
            }
            out.tokens.add(&item.request);
            writer.write_all(line.as_bytes()).await.map_err(io)?;
            writer.write_all(b"\n").await.map_err(io)?;
        }
        writer.flush().await.map_err(io)?;
        Ok(out)
    }

    /// Rewrites the snapshot so every row carries `model`, as inline rows do, one row at a time.
    async fn set_models(&mut self, model: &str) -> Result<(), LlmError> {
        use tokio::io::AsyncWriteExt;
        if !self.unset_models {
            return Ok(());
        }
        let mut reader = JsonlItemReader::open(self.snapshot.as_path()).await?;
        let (snapshot, file) = TempJsonl::create()?;
        let mut writer = tokio::io::BufWriter::new(file);
        let io = |e: std::io::Error| LlmError::transient(format!("batch snapshot: {e}"));
        while let Some(mut item) = reader.next_item().await? {
            item.request.model = model.to_string();
            let mut line =
                serde_json::to_vec(&item).map_err(|e| LlmError::invalid_request(e.to_string()))?;
            line.push(b'\n');
            writer.write_all(&line).await.map_err(io)?;
        }
        writer.flush().await.map_err(io)?;
        self.snapshot = snapshot;
        self.unset_models = false;
        Ok(())
    }
}

/// Pluggable provider registration contract for adding third-party or custom model backends
/// to [`ClientBuilder::with_plugin`].
pub trait ProviderPlugin: Send + Sync {
    /// A short name for the provider, for logs and diagnostics.
    fn name(&self) -> &str;

    /// Builds the endpoint entry for endpoint `id`. `transport` is the client's shared HTTP
    /// transport; use it so the endpoint shares the connection pool and transport settings.
    /// The returned entry must use the supplied `id`.
    fn register(&self, id: String, transport: &HttpTransport) -> Result<EndpointEntry, LlmError>;
}

/// The smallest context window a provider's error can teach the client. A smaller figure is
/// more likely a different limit that the error text names than a model's window.
const MIN_OBSERVED_WINDOW: u64 = 1_024;

/// Context windows providers have reported for models, by endpoint id and canonical model id.
/// A window is only ever lowered. The catalog is not touched, so a refresh or rediscovery of it
/// cannot raise a window the provider has refused. A model served by several endpoints keeps a
/// window for each.
struct ObservedWindows {
    learn: bool,
    by_route: Mutex<HashMap<(String, String), u64>>,
}

impl ObservedWindows {
    fn new(learn: bool) -> Self {
        Self {
            learn,
            by_route: Mutex::default(),
        }
    }

    fn map(&self) -> std::sync::MutexGuard<'_, HashMap<(String, String), u64>> {
        self.by_route
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn key(catalog: &Catalog, endpoint: &str, model: &str) -> (String, String) {
        let model = model.strip_prefix("models/").unwrap_or(model);
        let id = catalog
            .resolve(model)
            .map_or_else(|| model.to_string(), |entry| entry.id.clone());
        (endpoint.to_string(), id)
    }

    fn get(&self, catalog: &Catalog, endpoint: &str, model: &str) -> Option<u64> {
        self.map()
            .get(&Self::key(catalog, endpoint, model))
            .copied()
    }

    /// `reported` (a window from the catalog or a listing) lowered to the observed window.
    fn cap(
        &self,
        catalog: &Catalog,
        endpoint: &str,
        model: &str,
        reported: Option<u64>,
    ) -> Option<u64> {
        match (
            reported.filter(|w| *w > 0),
            self.get(catalog, endpoint, model),
        ) {
            (Some(w), Some(o)) => Some(w.min(o)),
            (w, o) => w.or(o),
        }
    }

    fn observe(&self, catalog: &Catalog, endpoint: &str, model: &str, window: u64) -> bool {
        if window < MIN_OBSERVED_WINDOW {
            return false;
        }
        let known = catalog
            .resolve(model)
            .map(|e| e.capabilities.context_window)
            .filter(|w| *w > 0);
        let key = Self::key(catalog, endpoint, model);
        let mut map = self.map();
        let current = match (known, map.get(&key).copied()) {
            (Some(k), Some(o)) => Some(k.min(o)),
            (k, o) => k.or(o),
        };
        if current.is_some_and(|c| window >= c) {
            return false;
        }
        map.insert(key, window);
        true
    }
}

/// One SDK route considered before dispatch. No prompt or credential material is included.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ChatRoutePreview {
    /// Configured endpoint identifier.
    pub endpoint: String,
    /// Actual model sent to the adapter.
    pub model: String,
    /// Wire protocol used by the candidate.
    pub protocol: WireProtocol,
    /// Where this attempt's price came from.
    pub price_source: connectllm_core::PriceSource,
    /// Conservative single-attempt quote, absent for unknown rates.
    pub reservation_microdollars: Option<u64>,
    /// Whether this endpoint runs locally.
    pub local: bool,
    /// Whether the operator declared zero retention.
    pub zdr: bool,
    /// Recent route history, if any.
    pub metrics: Option<crate::ewma::RouteMetrics>,
}

#[derive(Clone)]
struct EndpointRouter {
    declared_ids: std::collections::HashSet<String>,
    cache_policy: crate::CachePolicy,
    affinity: bool,
    prefixes: Arc<crate::cache_policy::PrefixHistory>,
    endpoints: Arc<BTreeMap<String, EndpointEntry>>,
    pii_policy: PiiPolicy,
    local_thresholds: LocalRoutingThresholds,
    catalog: Arc<Catalog>,
    windows: Arc<ObservedWindows>,
    ewma: Arc<EwmaTracker>,
    discovery: Arc<DiscoveryCache>,
    fallback_price: Option<connectllm_core::ModelPricing>,
    /// `(endpoint, model)` pairs that answered with a Retry-After hint, and when it expires.
    cooldowns: Arc<std::sync::Mutex<HashMap<(String, String), Instant>>>,
}

struct ChatCandidates {
    targets: Vec<(String, String)>,
    strategy: Option<SmartStrategy>,
    discover: bool,
    pii: PiiConstraint,
}

/// What the PII policy requires of the endpoint that serves one request.
#[derive(Debug, Clone, Copy, Default)]
struct PiiConstraint {
    force_local: bool,
    force_zdr: bool,
}

impl PiiConstraint {
    fn allows(&self, entry: &EndpointEntry) -> bool {
        (!self.force_local || entry.local) && (!self.force_zdr || entry.zdr)
    }

    /// Rejects a pinned endpoint that the policy rules out. `label` names the operation in
    /// the message (`"embeddings "`, `"rerank "`, or empty for chat).
    fn check_pinned(
        &self,
        entry: &EndpointEntry,
        label: &str,
        model: &str,
    ) -> Result<(), LlmError> {
        let reason = if self.force_local && !entry.local {
            "is not local"
        } else if self.force_zdr && !entry.zdr {
            "is neither local nor ZDR"
        } else {
            return Ok(());
        };
        Err(LlmError::ContentFiltered {
            message: format!(
                "PII detected: pinned {label}endpoint `{}` {reason}",
                entry.id
            ),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(entry.id.clone()).with_model(model.to_string()),
            ),
        })
    }
}

impl EndpointRouter {
    /// Applies the client's PII policy to one request. `scan` runs only when the policy is on.
    /// `Block` rejects a request with findings; the pin policies return the constraint the
    /// serving endpoint must meet.
    fn pii_constraint(
        &self,
        operation: &str,
        scan: impl FnOnce() -> Vec<PiiKind>,
    ) -> Result<PiiConstraint, LlmError> {
        if self.pii_policy == PiiPolicy::Disabled {
            return Ok(PiiConstraint::default());
        }
        let hits = scan();
        if hits.is_empty() {
            return Ok(PiiConstraint::default());
        }
        match self.pii_policy {
            PiiPolicy::Disabled => Ok(PiiConstraint::default()),
            PiiPolicy::Block => Err(LlmError::ContentFiltered {
                message: format!("{operation} blocked by PiiPolicy::Block ({hits:?})"),
                provenance: Default::default(),
            }),
            PiiPolicy::PinToLocalOnly => Ok(PiiConstraint {
                force_local: true,
                force_zdr: false,
            }),
            PiiPolicy::PinToLocalOrZdr => Ok(PiiConstraint {
                force_local: false,
                force_zdr: true,
            }),
        }
    }

    /// Picks the single endpoint for a non-chat call (embeddings, rerank, token counting,
    /// batch): the pinned endpoint, or under smart routing the first fallback-chain entry (or
    /// else the first registered endpoint) that `has_capability` accepts and that meets the
    /// routing and PII constraints. Returns the entry and the model to send.
    fn resolve_single_target<'r>(
        &'r self,
        ctx: &'r CallContext,
        pii: PiiConstraint,
        capability: &str,
        label: &str,
        request_model: &str,
        has_capability: impl Fn(&EndpointEntry, &str, bool) -> bool,
    ) -> Result<(&'r EndpointEntry, String), LlmError> {
        let request_route = parse_virtual_route(request_model);
        let mut pii = pii;
        if let Some(r) = &request_route {
            pii.force_local |= r.require_local;
            pii.force_zdr |= r.require_zdr;
        }
        let eligible = |entry: &EndpointEntry, model: &str, require_zdr: bool| {
            let suffix = parse_virtual_route(model);
            let needs_retention =
                require_zdr || pii.force_zdr || suffix.as_ref().is_some_and(|r| r.require_zdr);
            let base = suffix
                .as_ref()
                .and_then(|r| r.base_model.as_deref())
                .unwrap_or(model);
            if !self.accepts_model(entry, base) {
                return false;
            }
            if capability == "embeddings"
                && entry
                    .declared_models
                    .get(base)
                    .is_some_and(|c| c.embeddings == connectllm_core::CapabilityLevel::Unsupported)
            {
                return false;
            }
            has_capability(entry, base, needs_retention)
        };
        match &ctx.routing {
            RoutingPolicy::Pinned { endpoint, model } => {
                let entry = self.endpoints.get(endpoint).ok_or_else(|| {
                    LlmError::invalid_request(format!("unknown endpoint `{endpoint}`"))
                })?;
                let base = resolve_pinned_model(entry, model, request_route.as_ref())?;
                pii.check_pinned(entry, label, &base)?;
                if !eligible(entry, model, false) {
                    return Err(LlmError::unsupported(capability, endpoint, base));
                }
                Ok((entry, base))
            }
            RoutingPolicy::Smart {
                require_zdr,
                require_local,
                fallback_chain,
                ..
            } => {
                let constraint = PiiConstraint {
                    force_zdr: *require_zdr || pii.force_zdr,
                    force_local: *require_local || pii.force_local,
                };
                let candidate = |ep: &'r EndpointEntry, model: &str| {
                    if !constraint.allows(ep) || !eligible(ep, model, *require_zdr) {
                        return None;
                    }
                    let base = resolve_pinned_model(ep, model, None).ok()?;
                    Some((ep, base))
                };
                let found = if fallback_chain.is_empty() {
                    self.endpoints
                        .values()
                        .find_map(|ep| candidate(ep, request_model))
                } else {
                    fallback_chain
                        .iter()
                        .find_map(|(id, model)| candidate(self.endpoints.get(id)?, model))
                };
                found.ok_or_else(|| {
                    LlmError::unsupported(
                        format!("compliant {capability} endpoint"),
                        "smart",
                        request_model,
                    )
                })
            }
            _ => Err(unknown_routing_policy()),
        }
    }

    /// Shared eligibility before any discovery or ranking. Quoting is synchronous
    /// so offline replay never depends on a model listing.
    fn chat_candidates(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<ChatCandidates, LlmError> {
        let pii = self.pii_constraint("request", || PiiScanner::scan_request(req))?;
        let virtual_route = parse_virtual_route(&req.model);
        let compaction = req
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .any(|b| matches!(b, ContentBlock::Compaction { .. }));
        let compatible =
            |entry: &EndpointEntry| !compaction || entry.protocol == WireProtocol::OpenResponses;

        match &ctx.routing {
            RoutingPolicy::Pinned { endpoint, model } => {
                let entry =
                    self.endpoints
                        .get(endpoint)
                        .ok_or_else(|| LlmError::InvalidRequest {
                            message: format!("unknown pinned endpoint `{endpoint}`"),
                            provenance: Box::new(
                                ErrorProvenance::for_endpoint(endpoint.clone())
                                    .with_model(model.clone()),
                            ),
                        })?;
                let pinned_model = resolve_pinned_model(entry, model, virtual_route.as_ref())?;
                pii.check_pinned(entry, "", &pinned_model)?;
                if !self.accepts_model(entry, &pinned_model) {
                    return Err(LlmError::unsupported(
                        "declared endpoint",
                        endpoint,
                        pinned_model,
                    ));
                }
                entry.check_declared_chat(&pinned_model, req, false)?;
                if !compatible(entry) {
                    return Err(LlmError::unsupported(
                        "Responses compaction replay",
                        endpoint,
                        pinned_model,
                    ));
                }
                Ok(ChatCandidates {
                    targets: vec![(endpoint.clone(), pinned_model)],
                    strategy: None,
                    discover: false,
                    pii,
                })
            }
            RoutingPolicy::Smart {
                strategy,
                require_zdr,
                require_local,
                fallback_chain,
            } => {
                let eff_strategy = virtual_route
                    .as_ref()
                    .map(|v| v.strategy)
                    .unwrap_or(*strategy);
                let constraint = PiiConstraint {
                    force_local: *require_local
                        || pii.force_local
                        || virtual_route.as_ref().is_some_and(|v| v.require_local),
                    force_zdr: *require_zdr
                        || pii.force_zdr
                        || virtual_route.as_ref().is_some_and(|v| v.require_zdr),
                };

                let mut raw_candidates: Vec<(String, String)> = Vec::new();
                if !fallback_chain.is_empty() {
                    // An explicit chain is the caller's choice of targets; it is not filtered
                    // by catalog or discovery membership.
                    for (ep_id, chain_model) in fallback_chain {
                        let model = real_chain_model(ep_id, chain_model)?;
                        if let Some(ep) = self.endpoints.get(ep_id)
                            && ep.chat.is_some()
                            && self.accepts_model(ep, &model)
                            && ep.check_declared_chat(&model, req, false).is_ok()
                            && compatible(ep)
                            && constraint.allows(ep)
                            && resolve_pinned_model(ep, chain_model, None).is_ok()
                        {
                            raw_candidates.push((ep_id.clone(), model));
                        }
                    }
                } else {
                    let model = match &virtual_route {
                        Some(route) => route.base_model.clone(),
                        None => Some(req.model.clone()),
                    }
                    .ok_or_else(|| LlmError::InvalidRequest {
                        message: format!(
                            "`{}` names a routing strategy, not a model: pass a fallback chain in \
                             the CallContext, or put the model before a suffix (`<model>:nitro`, \
                             `<model>:floor`, `<model>:local`, `<model>:zdr`)",
                            req.model
                        ),
                        provenance: Box::new({
                            let mut prov = ErrorProvenance::default();
                            prov.model = Some(req.model.clone());
                            prov
                        }),
                    })?;
                    let candidates = self.endpoints.values().filter(|ep| {
                        ep.chat.is_some()
                            && self.accepts_model(ep, &model)
                            && ep.check_declared_chat(&model, req, false).is_ok()
                            && compatible(ep)
                            && constraint.allows(ep)
                    });
                    raw_candidates = candidates
                        .map(|ep| (ep.id.clone(), model.clone()))
                        .collect();
                }
                Ok(ChatCandidates {
                    targets: raw_candidates,
                    strategy: Some(eff_strategy),
                    discover: fallback_chain.is_empty(),
                    pii,
                })
            }
            _ => Err(unknown_routing_policy()),
        }
    }

    async fn resolve_targets(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        preview: bool,
    ) -> Result<Vec<(String, String)>, LlmError> {
        let ChatCandidates {
            targets: mut raw_candidates,
            strategy,
            discover,
            pii,
        } = self.chat_candidates(ctx, req)?;
        let Some(eff_strategy) = strategy else {
            return Ok(raw_candidates);
        };
        if discover {
            let checks = raw_candidates.into_iter().map(|(id, model)| async move {
                self.serves(ctx, &self.endpoints[&id], &model)
                    .await
                    .then_some((id, model))
            });
            raw_candidates = futures_util::stream::iter(checks.collect::<Vec<_>>())
                .buffered(8)
                .filter_map(std::future::ready)
                .collect()
                .await;
        }
        if raw_candidates.is_empty() {
            if pii.force_local || pii.force_zdr {
                return Err(LlmError::ContentFiltered {
                    message: "PII detected and no compliant local/ZDR endpoint available".into(),
                    provenance: Default::default(),
                });
            }
            return Err(LlmError::unsupported(
                "chat routing target",
                "smart",
                req.model.clone(),
            ));
        }

        self.rank(ctx, req, eff_strategy, raw_candidates, preview)
            .await
    }

    async fn rank(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        strategy: SmartStrategy,
        mut candidates: Vec<(String, String)>,
        preview: bool,
    ) -> Result<Vec<(String, String)>, LlmError> {
        match strategy {
            SmartStrategy::LocalFirst => {
                let checks = candidates.into_iter().map(|(ep_id, model)| async move {
                    let ep = &self.endpoints[&ep_id];
                    let rank: u8 = if !ep.local {
                        1
                    } else if self.local_endpoint_ready(ctx, ep, &model, req).await {
                        0
                    } else {
                        2
                    };
                    (rank, ep_id, model)
                });
                let mut scored = futures_util::stream::iter(checks.collect::<Vec<_>>())
                    .buffered(8)
                    .collect::<Vec<_>>()
                    .await;
                scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                if self.affinity
                    && scored.len() > 1
                    && scored.iter().all(|(_, _, model)| model == &scored[0].2)
                    && let Some(key) = req
                        .cache_affinity_key
                        .as_ref()
                        .map(|k| sha256(k.as_bytes()))
                        .or_else(|| crate::cache_policy::prefix(req))
                {
                    scored.sort_by_cached_key(|(rank, id, _)| {
                        (
                            *rank,
                            std::cmp::Reverse(sha256(&[key.as_slice(), id.as_bytes()].concat())),
                        )
                    });
                }
                Ok(scored.into_iter().map(|(_, e, m)| (e, m)).collect())
            }
            SmartStrategy::Fastest | SmartStrategy::FirstToken | SmartStrategy::Completion => {
                let mut scored = Vec::with_capacity(candidates.len());
                for (ep_id, model) in candidates {
                    let score = if strategy == SmartStrategy::Fastest {
                        self.ewma.latency_score(&ep_id, &model).await
                    } else {
                        self.ewma
                            .metrics(&ep_id, &model)
                            .await
                            .map_or(f64::INFINITY, |m| {
                                // Recorded TPS already includes startup time.
                                let duration = if strategy == SmartStrategy::FirstToken {
                                    m.ewma_ttft_ms
                                } else {
                                    m.ewma_ttft_ms.max(
                                        1000.0 * f64::from(req.max_output_tokens.unwrap_or(512))
                                            / m.ewma_tps.max(1.0),
                                    )
                                };
                                duration + m.ewma_error_rate * 10_000.0
                            })
                    };
                    scored.push((score, ep_id, model));
                }
                scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                if scored.len() > 1
                    && !preview
                    && self.ewma.probe_due()
                    && let Some(i) = scored.iter().position(|(score, _, _)| !score.is_finite())
                {
                    let trial = scored.remove(i);
                    scored.insert(0, trial);
                }
                Ok(scored.into_iter().map(|(_, e, m)| (e, m)).collect())
            }
            SmartStrategy::Cheapest | SmartStrategy::EstimatedCost => {
                let estimate =
                    (strategy == SmartStrategy::EstimatedCost).then(|| estimate_chat_tokens(req));
                // Ties on price go to the faster route (EWMA), then to the endpoint id.
                let mut scored = Vec::with_capacity(candidates.len());
                for (ep_id, model) in candidates {
                    let ep = &self.endpoints[&ep_id];
                    let cost = if !ep.billable() {
                        0
                    } else if let Some(input) = estimate {
                        let mut usage = Usage::default();
                        usage.input_tokens = input;
                        usage.output_tokens = u64::from(req.max_output_tokens.unwrap_or(512));
                        usage.speed.clone_from(&req.speed);
                        usage.service_tier.clone_from(&req.service_tier);
                        usage.inference_geo =
                            req.inference_geo.clone().or_else(|| ep.billing_geo.clone());
                        if req.cache_affinity_key.is_some()
                            && let Some(metrics) = self.ewma.metrics(&ep_id, &model).await
                        {
                            usage.cached_input_tokens = Some(
                                (metrics.ewma_cache_hit_rate.clamp(0., 1.) * input as f64) as u64,
                            );
                        }
                        self.catalog
                            .billable_price(&model)
                            .or(self.fallback_price.as_ref())
                            .map_or(u64::MAX, |p| usage.estimate_cost_microdollars(p))
                    } else {
                        self.catalog
                            .billable_price(&model)
                            .or(self.fallback_price.as_ref())
                            .map_or(u64::MAX, |p| {
                                p.input_micros_per_1m.saturating_add(p.output_micros_per_1m)
                            })
                    };
                    let latency = self.ewma.latency_score(&ep_id, &model).await;
                    scored.push((cost, latency, ep_id, model));
                }
                scored.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.total_cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                Ok(scored.into_iter().map(|(_, _, e, m)| (e, m)).collect())
            }
            SmartStrategy::CacheSticky => {
                candidates.sort_by(|a, b| a.0.cmp(&b.0));
                if let Some(key) = &req.cache_affinity_key {
                    // Rendezvous hashing preserves relative order when a target joins or leaves.
                    candidates.sort_by_cached_key(|(ep, model)| {
                        std::cmp::Reverse(sha256(
                            format!("{}:{key}{}:{ep}{model}", key.len(), ep.len()).as_bytes(),
                        ))
                    });
                }
                Ok(candidates)
            }
            _ => Err(LlmError::invalid_request(format!(
                "smart routing strategy {strategy:?} is not supported by this version of connectllm-engine"
            ))),
        }
    }

    fn accepts_model(&self, ep: &EndpointEntry, model: &str) -> bool {
        if !ep.declared_models.is_empty() {
            return ep.declared_models.contains_key(model);
        }
        !self.declared_ids.contains(model)
    }

    /// Whether `ep` serves `model`: by its discovered model list when it has discovery or a
    /// local lifecycle and the listing succeeds, otherwise by the catalog (the model is known
    /// and belongs to a provider family this endpoint's protocol serves).
    async fn serves(&self, ctx: &CallContext, ep: &EndpointEntry, model: &str) -> bool {
        if !self.accepts_model(ep, model) {
            return false;
        }
        if !ep.declared_models.is_empty() {
            return true;
        }
        if (ep.discovery.is_some() || ep.lifecycle.is_some())
            && let Some(ids) = self.discovery.served_models(ctx, ep).await
        {
            return ids.iter().any(|id| self.same_model(id, model));
        }
        self.catalog
            .resolve(model)
            .is_some_and(|entry| catalog_family_served_by(entry, ep))
    }

    fn same_model(&self, a: &str, b: &str) -> bool {
        let a = a.strip_prefix("models/").unwrap_or(a);
        let b = b.strip_prefix("models/").unwrap_or(b);
        a == b
            || matches!(
                (self.catalog.resolve(a), self.catalog.resolve(b)),
                (Some(x), Some(y)) if x.id == y.id
            )
    }

    /// A local endpoint is ready when its runtime lists an instance of exactly this model that
    /// is loaded (if required), under the queue-depth threshold, and has room for the prompt
    /// and any requested output allowance.
    /// Listings come from a short-lived cache, so routing and retries do not call the runtime
    /// on every request.
    async fn local_endpoint_ready(
        &self,
        ctx: &CallContext,
        ep: &EndpointEntry,
        model: &str,
        req: &ChatRequest,
    ) -> bool {
        if ep.lifecycle.is_none() {
            return true;
        }
        let Some(instances) = self.discovery.instances(ctx, ep).await else {
            return false;
        };
        let est_tokens =
            estimate_chat_tokens(req).saturating_add(u64::from(req.max_output_tokens.unwrap_or(0)));
        instances
            .iter()
            .filter(|inst| self.same_model(&inst.id, model))
            .any(|inst| {
                (!self.local_thresholds.require_loaded || inst.loaded)
                    && inst.queue_depth.unwrap_or(0) <= self.local_thresholds.max_queue_depth
                    && self
                        .windows
                        .cap(&self.catalog, &ep.id, &inst.id, inst.active_context_window)
                        .is_none_or(|ctx_win| est_tokens <= ctx_win)
            })
    }

    /// Drops candidates still inside a Retry-After window from an earlier call. If every
    /// candidate is cooling down, returns `RateLimited` with the shortest remaining wait, so
    /// the retry layer waits exactly that long instead of calling early.
    fn skip_cooling(
        &self,
        targets: Vec<(String, String)>,
    ) -> Result<Vec<(String, String)>, LlmError> {
        let now = Instant::now();
        let mut cooldowns = self
            .cooldowns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cooldowns.retain(|_, until| *until > now);
        let mut shortest: Option<Duration> = None;
        let mut ready = Vec::with_capacity(targets.len());
        for target in targets {
            match cooldowns.get(&target) {
                Some(until) => {
                    let wait = until.saturating_duration_since(now);
                    shortest = Some(shortest.map_or(wait, |s| s.min(wait)));
                }
                None => ready.push(target),
            }
        }
        if ready.is_empty()
            && let Some(wait) = shortest
        {
            return Err(LlmError::RateLimited {
                message: "every routing candidate is inside its Retry-After window".into(),
                retry_after: Some(wait),
                provenance: Default::default(),
            });
        }
        Ok(ready)
    }

    /// Bookkeeping after a candidate fails: endpoint-health EWMA, Retry-After cooldown, and
    /// dropping the cached model listing when the endpoint said the model is not there.
    async fn note_failure(&self, ep_id: &str, model: &str, err: &LlmError) {
        self.ewma.record_failure(ep_id, model, err).await;
        if let LlmError::RateLimited {
            retry_after: Some(wait),
            ..
        } = err
            && let Some(until) = Instant::now().checked_add(*wait)
        {
            self.cooldowns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry((ep_id.to_string(), model.to_string()))
                .and_modify(|at| *at = (*at).max(until))
                .or_insert(until);
        }
        if is_model_unavailable(err) || err.disposition() == ErrorDisposition::FailoverAllowed {
            self.discovery.invalidate(ep_id);
        }
    }

    fn fill_cost(&self, is_local: bool, usage: &mut Usage, resolved_model: &str, model: &str) {
        fill_cost_from_catalog(
            &self.catalog,
            self.fallback_price.as_ref(),
            is_local,
            usage,
            resolved_model,
            model,
        );
    }
}

fn fill_cost_from_catalog(
    catalog: &Catalog,
    fallback: Option<&connectllm_core::ModelPricing>,
    is_local: bool,
    usage: &mut Usage,
    resolved_model: &str,
    model: &str,
) {
    if is_local {
        usage.cost_microdollars = Some(0);
    } else if usage.cost_microdollars.is_none()
        && let Some(pricing) = catalog
            .billable_price(model)
            .or(fallback)
            .or_else(|| catalog.billable_price(resolved_model))
    {
        // Each iteration (a compaction pass, a fallback model's attempt) at its model's rates.
        usage.cost_microdollars =
            Some(usage.estimate_cost_by_model(pricing, |m| {
                catalog.billable_price(m).or(fallback).cloned()
            }));
    }
}

/// `quote` bounded by the prices of the fallback models `req` names, where they are known.
/// An unpriced fallback model is bounded by `fallback` (the operator's fallback price), if set.
fn with_alternates(
    mut quote: BudgetQuote,
    catalog: &Catalog,
    fallback: Option<&connectllm_core::ModelPricing>,
    req: &ChatRequest,
) -> BudgetQuote {
    for model in req.fallback_models() {
        if let Some(pricing) = catalog.billable_price(model).or(fallback) {
            quote = quote.with_alternate(pricing.clone());
        }
    }
    quote
}

/// Resolves the model for a pinned call. The pinned model is authoritative: a request model
/// whose routing suffix names a different base model is rejected instead of silently
/// replacing it, and `:local` / `:zdr` (on either the request or the pinned model) must be
/// satisfied by the pinned endpoint. `:nitro` and `:floor` have nothing to choose between
/// and are accepted. A bare `route:*` can never be pinned, because it is not a model.
fn resolve_pinned_model(
    entry: &EndpointEntry,
    pinned: &str,
    request_route: Option<&VirtualRoute>,
) -> Result<String, LlmError> {
    let invalid = |message: String| LlmError::InvalidRequest {
        message,
        provenance: Box::new(
            ErrorProvenance::for_endpoint(entry.id.clone()).with_model(pinned.to_string()),
        ),
    };
    let pinned_route = parse_virtual_route(pinned);
    let pinned_model = match &pinned_route {
        None => pinned.to_string(),
        Some(route) => route.base_model.clone().ok_or_else(|| {
            invalid(format!(
                "pinned model `{pinned}` is a routing strategy, not a model; pin a real model"
            ))
        })?,
    };
    if !entry.declared_models.is_empty() && !entry.declared_models.contains_key(&pinned_model) {
        return Err(invalid(format!(
            "model `{pinned_model}` not declared by `{}`",
            entry.id
        )));
    }
    if let Some(base) = request_route.and_then(|r| r.base_model.as_deref())
        && base != pinned_model
    {
        return Err(invalid(format!(
            "request model `{base}` (with a routing suffix) conflicts with the model \
                 `{pinned_model}` pinned to `{}`; a suffix cannot change a pinned model",
            entry.id
        )));
    }
    for route in [pinned_route.as_ref(), request_route].into_iter().flatten() {
        if route.require_local && !entry.local {
            return Err(invalid(format!(
                "`:local` requires a local endpoint, but pinned endpoint `{}` is not local",
                entry.id
            )));
        }
        if route.require_zdr && !entry.zdr {
            return Err(invalid(format!(
                "`:zdr` requires a ZDR or local endpoint, but pinned endpoint `{}` is neither",
                entry.id
            )));
        }
    }
    Ok(pinned_model)
}

/// The model to send for one fallback-chain entry: a suffix is stripped to its base model,
/// and a bare `route:*` entry is rejected because it names no model.
fn real_chain_model(ep_id: &str, chain_model: &str) -> Result<String, LlmError> {
    match parse_virtual_route(chain_model) {
        None => Ok(chain_model.to_string()),
        Some(route) => route.base_model.ok_or_else(|| LlmError::InvalidRequest {
            message: format!(
                "fallback chain entry `{ep_id}`/`{chain_model}` is a routing strategy, not a model"
            ),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(ep_id.to_string())
                    .with_model(chain_model.to_string()),
            ),
        }),
    }
}

/// Whether a catalog entry belongs to a provider family that `ep`'s wire protocol serves.
/// Used only when the endpoint cannot list its models.
fn catalog_family_served_by(entry: &CatalogModelEntry, ep: &EndpointEntry) -> bool {
    if ep.local {
        return entry.capabilities.local;
    }
    let family = entry.provider_family.as_str();
    match ep.protocol {
        WireProtocol::AnthropicMessages => family == "anthropic",
        WireProtocol::GeminiGenerate
        | WireProtocol::GeminiInteractions
        | WireProtocol::VertexGenerate => {
            matches!(family, "gemini" | "google" | "vertex")
        }
        WireProtocol::BedrockConverse | WireProtocol::BedrockInvoke => family == "bedrock",
        WireProtocol::OpenResponses | WireProtocol::OpenAiChat => {
            !entry.capabilities.local
                && !matches!(
                    family,
                    "anthropic" | "gemini" | "google" | "vertex" | "bedrock"
                )
        }
        WireProtocol::OllamaNative
        | WireProtocol::LmStudioNative
        | WireProtocol::LlamaCppNative
        | WireProtocol::VllmNative => entry.capabilities.local,
        WireProtocol::Custom => false,
        _ => false,
    }
}

/// The error for a [`RoutingPolicy`] variant this version of the engine does not know.
fn unknown_routing_policy() -> LlmError {
    LlmError::invalid_request(
        "this routing policy is not supported by this version of connectllm-engine",
    )
}

/// A 404 or a provider "model not found" code: the model is not served by that endpoint, so
/// another candidate may still serve it.
fn is_model_unavailable(err: &LlmError) -> bool {
    let LlmError::InvalidRequest {
        message,
        provenance,
    } = err
    else {
        return false;
    };
    let code = provenance
        .provider_code
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    provenance.http_status == Some(404)
        || code.contains("model_not_found")
        || code == "not_found"
        || code.contains("resourcenotfound")
        || message.to_ascii_lowercase().contains("model_not_found")
}

/// Whether the router may move on to the next candidate after `err`.
fn should_failover(err: &LlmError) -> bool {
    if !crate::accounting::enabled() && err.provenance().is_some_and(|p| p.usage.is_some()) {
        return false;
    }
    matches!(
        err.disposition(),
        ErrorDisposition::RetryAfter(_) | ErrorDisposition::FailoverAllowed
    ) || is_model_unavailable(err)
}

/// Guarantees that a chat stream ends with exactly one `MessageEnd` or one `Err`, and nothing
/// after it. A stream that stops without either yields `LlmError::Transient` ("stream ended
/// before terminal event"), so a cut-off stream is never mistaken for a complete answer.
pub(crate) fn ensure_terminal_event(
    mut inner: BoxStream<'static, Result<StreamEvent, LlmError>>,
) -> BoxStream<'static, Result<StreamEvent, LlmError>> {
    Box::pin(async_stream::stream! {
        let mut provenance = ErrorProvenance::default();
        loop {
            match inner.next().await {
                Some(Ok(StreamEvent::MessageStart { endpoint, model, provider_request_id })) => {
                    provenance.endpoint = Some(endpoint.clone());
                    provenance.model = Some(model.clone());
                    provenance.provider_request_id.clone_from(&provider_request_id);
                    yield Ok(StreamEvent::MessageStart { endpoint, model, provider_request_id });
                }
                Some(Ok(end @ StreamEvent::MessageEnd { .. })) => {
                    yield Ok(end);
                    return;
                }
                Some(Ok(event)) => yield Ok(event),
                Some(Err(err)) => {
                    yield Err(err);
                    return;
                }
                None => {
                    yield Err(LlmError::Transient {
                        message: "stream ended before terminal event".into(),
                        provenance: Box::new(provenance),
                    });
                    return;
                }
            }
        }
    })
}

/// The region of an OpenAI regional-processing host (`https://eu.api.openai.com/v1` is `eu`),
/// whose calls OpenAI bills with its data-residency uplift. Regions that store data in-region
/// but do not process it there (`ca`, `sg`, `kr`, `gb`) are not included.
#[cfg(feature = "openai")]
pub(crate) fn openai_residency_geo(base_url: &str) -> Option<String> {
    let url = url::Url::parse(base_url).ok()?;
    let region = url.host_str()?.strip_suffix(".api.openai.com")?;
    ["us", "eu", "au", "jp", "in", "ae"]
        .contains(&region)
        .then(|| region.to_string())
}

/// The price of one call to `model` on `entry`: free on an unbilled endpoint, else the catalog
/// price, else unknown.
fn target_price(catalog: &Catalog, entry: Option<&EndpointEntry>, model: &str) -> CallPrice {
    if entry.is_some_and(|e| !e.billable()) {
        return CallPrice::Free;
    }
    match catalog.billable_price(model).cloned() {
        Some(pricing) => CallPrice::Priced(pricing),
        None => CallPrice::Unknown,
    }
}

/// `chat` and `chat_stream` wait for the answer, so a background request is refused there.
fn reject_background(req: &ChatRequest) -> Result<(), LlmError> {
    if req.background.is_some() {
        return Err(LlmError::invalid_request(
            "a background request is submitted with `Client::submit_background` or \
             `submit_background_stream`, not sent as a chat call",
        ));
    }
    Ok(())
}

/// The bytes of text, tool input and reasoning in `resp`'s message, from which a missing
/// output count is estimated.
fn output_bytes(resp: &ChatResponse) -> u64 {
    resp.message
        .content
        .iter()
        .map(|block| match block {
            ContentBlock::Text { text, .. } => text.len(),
            ContentBlock::ToolUse { input, .. } => serialized_len(input),
            ContentBlock::Reasoning(r) => {
                r.text.as_ref().map_or(0, String::len)
                    + r.summary.iter().map(String::len).sum::<usize>()
            }
            _ => 0,
        } as u64)
        .sum()
}

/// Reserve for the most expensive eligible target, before dynamic discovery.
fn chat_quote(
    router: &EndpointRouter,
    ctx: &CallContext,
    req: &ChatRequest,
) -> Result<BudgetQuote, LlmError> {
    let catalog = &router.catalog;
    let targets = router.chat_candidates(ctx, req)?.targets;
    let input_tokens = estimate_chat_tokens(req);
    let output_tokens = req.max_output_tokens.map(u64::from).unwrap_or_else(|| {
        targets
            .iter()
            .filter_map(|(_, m)| catalog.resolve(m))
            .map(|c| c.capabilities.max_output_tokens)
            .filter(|&n| n > 0)
            .max()
            .unwrap_or(DEFAULT_RESERVED_OUTPUT_TOKENS)
    });
    let mut quote = with_alternates(
        BudgetQuote::new(CallPrice::Free, input_tokens, output_tokens).for_request(req),
        catalog,
        router.fallback_price.as_ref(),
        req,
    );
    // A bare `route:*` target is rejected by the router before anything is sent.
    let mut price = CallPrice::Free;
    let mut highest = 0u64;
    let mut geo = None;
    for (entry, model) in &targets {
        let endpoint = router.endpoints.get(entry);
        let mut candidate = target_price(catalog, endpoint, model);
        if matches!(candidate, CallPrice::Unknown)
            && let Some(p) = router.fallback_price.as_ref()
        {
            candidate = CallPrice::Priced(p.clone());
        }
        match candidate {
            CallPrice::Free => {}
            CallPrice::Unknown => {
                price = CallPrice::Unknown;
                break;
            }
            CallPrice::Priced(pricing) => {
                // Each target is priced in its endpoint's billing geography.
                let mut target = quote.clone();
                if target.inference_geo.is_none() {
                    target.inference_geo = endpoint.and_then(|e| e.billing_geo.clone());
                }
                let amount = target.upper_amount(&pricing);
                if matches!(price, CallPrice::Free) || amount > highest {
                    highest = amount;
                    price = CallPrice::Priced(pricing);
                    geo = target.inference_geo;
                }
            }
        }
    }
    quote.price = if !matches!(price, CallPrice::Free)
        && router.fallback_price.is_none()
        && req
            .fallback_models()
            .any(|m| catalog.billable_price(m).is_none())
    {
        CallPrice::Unknown
    } else {
        price
    };
    quote.inference_geo = geo.or(quote.inference_geo);
    Ok(quote)
}

/// The JSON length of a content kind this version does not know, so the estimate still counts it.
fn serialized_len(value: &impl serde::Serialize) -> usize {
    serde_json::to_string(value).map_or(0, |s| s.len())
}

/// Rough input token estimate: 4 bytes per token for text and JSON, a flat amount per media block.
pub fn estimate_chat_input_tokens(req: &ChatRequest) -> u64 {
    let mut bytes: u64 = 0;
    let mut media: u64 = 0;
    let add = |bytes: &mut u64, n: usize| *bytes = bytes.saturating_add(n as u64);
    for msg in &req.messages {
        add(&mut bytes, 4);
        for block in &msg.content {
            match block {
                ContentBlock::Text { text, .. } => add(&mut bytes, text.len()),
                ContentBlock::Reasoning(r) => {
                    add(&mut bytes, r.text.as_deref().map_or(0, str::len));
                    for part in &r.summary {
                        add(&mut bytes, part.len());
                    }
                }
                ContentBlock::ToolUse { name, input, .. } => {
                    add(&mut bytes, name.len() + input.to_string().len());
                }
                ContentBlock::ToolResult { content, .. } => {
                    for c in content {
                        match c {
                            ToolResultContent::Text { text } => add(&mut bytes, text.len()),
                            ToolResultContent::Json { value } => {
                                add(&mut bytes, value.to_string().len())
                            }
                            ToolResultContent::Media { .. } => media += 1,
                            other => add(&mut bytes, serialized_len(other)),
                        }
                    }
                }
                ContentBlock::Media { .. } => media += 1,
                ContentBlock::Compaction { .. } => add(&mut bytes, serialized_len(block)),
                other => add(&mut bytes, serialized_len(other)),
            }
        }
    }
    for tool in &req.tools {
        add(
            &mut bytes,
            tool.name.len()
                + tool.description.as_deref().map_or(0, str::len)
                + tool.parameters.to_string().len(),
        );
    }
    if !req.extra_params.is_empty() {
        add(&mut bytes, serialized_len(&req.extra_params));
    }
    if req.response_format.is_some() {
        add(&mut bytes, serialized_len(&req.response_format));
    }
    bytes.div_ceil(4).saturating_add(media.saturating_mul(1600))
}

/// Input token estimate for plain text inputs (embeddings, rerank).
pub fn estimate_text_tokens<'a>(texts: impl IntoIterator<Item = &'a str>) -> u64 {
    texts
        .into_iter()
        .map(|t| t.len() as u64)
        .sum::<u64>()
        .div_ceil(4)
}

pub(crate) use estimate_chat_input_tokens as estimate_chat_tokens;

/// The request a failover loop sends to its targets: a copy for each target that has another
/// after it, and the caller's request itself for the last, so a call with one target never
/// copies its request. The input-token estimate is taken from the caller's request, before the
/// last target takes it.
struct FailoverRequest {
    req: Option<ChatRequest>,
    input_estimate: Option<u64>,
}

impl FailoverRequest {
    fn new(req: ChatRequest) -> Self {
        Self {
            req: Some(req),
            input_estimate: None,
        }
    }

    /// The request for a target serving `model`; `last` hands over the caller's request.
    fn for_target(&mut self, model: &str, last: bool) -> ChatRequest {
        let mut routed = if last {
            self.input_estimate();
            self.req.take()
        } else {
            self.req.clone()
        }
        .expect("no target follows the last");
        model.clone_into(&mut routed.model);
        routed
    }

    /// [`estimate_chat_tokens`] of the caller's request.
    fn input_estimate(&mut self) -> u64 {
        let req = &self.req;
        *self.input_estimate.get_or_insert_with(|| {
            estimate_chat_tokens(req.as_ref().expect("estimated before the last target"))
        })
    }
}

impl EndpointRouter {
    /// The price and quote one attempt of `req` on `entry` is admitted at.
    fn attempt_quote(
        &self,
        entry: &EndpointEntry,
        req: &ChatRequest,
    ) -> (connectllm_core::PriceSource, BudgetQuote) {
        use connectllm_core::PriceSource;
        let (source, price) = match target_price(&self.catalog, Some(entry), &req.model) {
            CallPrice::Free => (PriceSource::Free, CallPrice::Free),
            CallPrice::Unknown => match &self.fallback_price {
                Some(p) => (PriceSource::Fallback, CallPrice::Priced(p.clone())),
                None => (PriceSource::Unknown, CallPrice::Unknown),
            },
            p => (PriceSource::Catalog, p),
        };
        let output_tokens = req
            .max_output_tokens
            .map(u64::from)
            .or_else(|| {
                self.catalog
                    .resolve(&req.model)
                    .map(|c| c.capabilities.max_output_tokens)
                    .filter(|n| *n > 0)
            })
            .unwrap_or(DEFAULT_RESERVED_OUTPUT_TOKENS);
        let mut quote =
            BudgetQuote::new(price, estimate_chat_tokens(req), output_tokens).for_request(req);
        if quote.inference_geo.is_none() {
            quote.inference_geo.clone_from(&entry.billing_geo);
        }
        if !matches!(source, PriceSource::Free)
            && self.fallback_price.is_none()
            && req
                .fallback_models()
                .any(|m| self.catalog.billable_price(m).is_none())
        {
            quote.price = CallPrice::Unknown;
            return (PriceSource::Unknown, quote);
        }
        let quote = if matches!(source, PriceSource::Free) {
            quote
        } else {
            with_alternates(quote, &self.catalog, self.fallback_price.as_ref(), req)
        };
        (source, quote)
    }

    async fn admit(
        &self,
        ctx: &CallContext,
        entry: &EndpointEntry,
        req: &ChatRequest,
    ) -> Result<Option<Attempt>, LlmError> {
        let attempt = Attempt::begin(ctx, &entry.id, &req.model, entry.chat_via_transport, || {
            self.attempt_quote(entry, req)
        })
        .await?;
        Ok(attempt.map(|attempt| attempt.with_model_prices(self.model_prices())))
    }

    fn model_prices(&self) -> crate::accounting::ModelPrices {
        let catalog = self.catalog.clone();
        let fallback = self.fallback_price.clone();
        Arc::new(move |model| catalog.billable_price(model).or(fallback.as_ref()).cloned())
    }
}

impl ChatModel for EndpointRouter {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let mut targets = self.skip_cooling(self.resolve_targets(ctx, &req, false).await?)?;
            if !ctx.allow_retries {
                targets.truncate(1);
            }
            let mut last_err = None;
            let mut req = FailoverRequest::new(req);

            for (idx, (ep_id, model)) in targets.iter().enumerate() {
                let Some(entry) = self.endpoints.get(ep_id) else {
                    continue;
                };
                let Some(chat_impl) = &entry.chat else {
                    continue;
                };
                if !note_upstream_attempt() {
                    break;
                }
                let mut routed_req = req.for_target(model, idx + 1 == targets.len());
                self.prefixes
                    .prepare(self.cache_policy, &self.catalog, entry, &mut routed_req);
                let attempt = self.admit(ctx, entry, &routed_req).await?;
                let (mut attempt, result) =
                    crate::accounting::dispatch(attempt, chat_impl.chat(ctx, routed_req)).await;
                match result {
                    Ok(mut resp) => {
                        entry.stamp_geo(&mut resp.usage);
                        let resolved = resp.meta.resolved_model.clone();
                        if attempt.is_some()
                            || resp.usage.missing()
                            || resp.usage.missing_input
                            || resp.usage.missing_output
                        {
                            let output = output_bytes(&resp);
                            if let Some(a) = &mut attempt {
                                a.success(&resp.usage, &resp.meta, output);
                            }
                            let output = output.div_ceil(4);
                            resp.usage.estimate_missing(req.input_estimate(), output);
                        }
                        self.fill_cost(!entry.billable(), &mut resp.usage, &resolved, model);
                        self.ewma
                            .record_success(
                                ep_id,
                                model,
                                resp.meta.ttft_ms,
                                resp.usage.output_tokens,
                                resp.meta.total_latency_ms,
                                resp.usage.cached_input_tokens.unwrap_or(0),
                                resp.usage.input_tokens,
                            )
                            .await;
                        return Ok(resp);
                    }
                    Err(mut err) => {
                        if let Some(a) = &mut attempt {
                            a.failure(&err);
                        }
                        if let Some(usage) = err.provenance_mut().and_then(|p| p.usage.as_mut()) {
                            entry.stamp_geo(usage);
                            usage.estimate_missing(req.input_estimate(), 0);
                            self.fill_cost(!entry.billable(), usage, model, model);
                        }
                        self.note_failure(ep_id, model, &err).await;
                        if idx + 1 < targets.len() && should_failover(&err) {
                            last_err = Some(err);
                            continue;
                        }
                        return Err(err);
                    }
                }
            }

            Err(last_err.unwrap_or_else(|| LlmError::invalid_request("no chat endpoint available")))
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let mut targets = self.skip_cooling(self.resolve_targets(ctx, &req, false).await?)?;
            targets.retain(|(id, model)| {
                self.endpoints[id]
                    .check_declared_chat(model, &req, true)
                    .is_ok()
            });
            if targets.is_empty() {
                return Err(LlmError::unsupported(
                    "streaming",
                    "declared endpoints",
                    &req.model,
                ));
            }
            if !ctx.allow_retries {
                targets.truncate(1);
            }
            let mut last_err = None;
            let mut req = FailoverRequest::new(req);

            for (idx, (ep_id, model)) in targets.iter().enumerate() {
                let Some(entry) = self.endpoints.get(ep_id) else {
                    continue;
                };
                let Some(chat_impl) = &entry.chat else {
                    continue;
                };
                let more_candidates = idx + 1 < targets.len();
                if !note_upstream_attempt() {
                    break;
                }
                let mut routed_req = req.for_target(model, !more_candidates);
                self.prefixes
                    .prepare(self.cache_policy, &self.catalog, entry, &mut routed_req);
                let attempt = self.admit(ctx, entry, &routed_req).await?;
                let (mut attempt, result) =
                    crate::accounting::dispatch(attempt, chat_impl.chat_stream(ctx, routed_req))
                        .await;
                let inner = match result {
                    Ok(stream) => {
                        stamp_stream_geo(ensure_terminal_event(stream), &entry.billing_geo)
                    }
                    Err(err) => {
                        if let Some(a) = &mut attempt {
                            a.failure(&err);
                        }
                        self.note_failure(ep_id, model, &err).await;
                        if more_candidates && should_failover(&err) {
                            last_err = Some(err);
                            continue;
                        }
                        return Err(err);
                    }
                };

                // Nothing has reached the caller yet, so an error before the first content
                // (even after `MessageStart`) can still fail over, or be retried, exactly
                // like a setup error.
                let (peeked, mut inner) =
                    match crate::interceptor::peek_to_first_content(ctx, inner).await {
                        Ok(read) => read,
                        Err(LlmError::Cancelled) => return Err(LlmError::Cancelled),
                        Err(err) => {
                            if let Some(a) = &mut attempt {
                                a.failure(&err);
                            }
                            self.note_failure(ep_id, model, &err).await;
                            if more_candidates && should_failover(&err) {
                                last_err = Some(err);
                                continue;
                            }
                            return Err(err);
                        }
                    };
                // The preamble is recorded now. The content event that ended the peek is
                // observed when the caller reads it, like every later event.
                if let Some(a) = &mut attempt {
                    for event in peeked.iter().filter(|e| crate::interceptor::is_preamble(e)) {
                        a.event(event);
                    }
                }
                let attempt = attempt.and_then(Attempt::watch);
                let router = self.clone();
                let catalog = self.catalog.clone();
                let fallback = self.fallback_price.clone();
                let ep_id_owned = ep_id.clone();
                let model_owned = model.clone();
                let input_estimate = req.input_estimate();
                let is_local = !entry.billable();
                let wrapped = async_stream::stream! {
                    let mut generated=0u64;
                    let mut pending: std::collections::VecDeque<_> = peeked.into_iter().map(Ok).collect();
                    loop {
                        let item = match pending.pop_front() {
                            Some(item) => {
                                if let (Some(a), Ok(event)) = (&attempt, &item)
                                    && !crate::interceptor::is_preamble(event)
                                {
                                    a.observe(&item);
                                }
                                Some(item)
                            }
                            None => {
                                let item = inner.next().await;
                                if let (Some(a), Some(event)) = (&attempt,&item) {
                                    a.observe(event);
                                }
                                item
                            },
                        };
                        let Some(item) = item else { break };
                        if let Ok(ev)=&item{generated=generated.saturating_add(ev.generated_bytes());}
                        match item {
                            Ok(StreamEvent::MessageEnd { finish_reason, mut usage, meta }) => {
                                usage.estimate_missing(input_estimate,generated.div_ceil(4));
                                fill_cost_from_catalog(
                                    &catalog,
                                    fallback.as_ref(),
                                    is_local,
                                    &mut usage,
                                    &meta.resolved_model,
                                    &model_owned,
                                );
                                router.ewma.record_success(
                                    &ep_id_owned,
                                    &model_owned,
                                    meta.ttft_ms,
                                    usage.output_tokens,
                                    meta.total_latency_ms,
                                    usage.cached_input_tokens.unwrap_or(0),
                                    usage.input_tokens,
                                )
                                .await;
                                yield Ok(StreamEvent::MessageEnd { finish_reason, usage, meta });
                            }
                            Err(err) => {
                                router.note_failure(&ep_id_owned, &model_owned, &err).await;
                                yield Err(err);
                            }
                            other => yield other,
                        }
                    }
                };
                return Ok(Box::pin(wrapped) as BoxStream<'static, Result<StreamEvent, LlmError>>);
            }

            Err(last_err.unwrap_or_else(|| {
                LlmError::invalid_request("no streaming chat endpoint available")
            }))
        })
    }
}

/// Fills the usage in `stream`'s usage updates and final event with `geo` where the provider
/// reported no inference geography (see `EndpointEntry::billing_geo`).
fn stamp_stream_geo(
    stream: BoxStream<'static, Result<StreamEvent, LlmError>>,
    geo: &Option<String>,
) -> BoxStream<'static, Result<StreamEvent, LlmError>> {
    let Some(geo) = geo.clone() else {
        return stream;
    };
    Box::pin(stream.map(move |mut item| {
        if let Ok(StreamEvent::UsageUpdate { usage } | StreamEvent::MessageEnd { usage, .. }) =
            &mut item
            && usage.inference_geo.is_none()
        {
            usage.inference_geo = Some(geo.clone());
        }
        item
    }))
}

/// Short-lived per-endpoint cache of model listings, so smart routing and LocalFirst
/// readiness checks do not list models over HTTP on every request and every retry. A failed
/// listing is cached too (as `None`) for the same time.
struct DiscoveryCache {
    ttl: Duration,
    served: CachedListings<String>,
    refresh: RefreshLocks,
    instances: CachedListings<LocalModelInstance>,
}

type RefreshLocks = std::sync::Mutex<HashMap<(String, bool), Arc<tokio::sync::Mutex<()>>>>;

/// Per-endpoint listings and when they were fetched; `None` records a failed listing.
type CachedListings<T> = std::sync::Mutex<HashMap<String, (Instant, Option<Arc<Vec<T>>>)>>;

impl DiscoveryCache {
    fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            served: Default::default(),
            refresh: Default::default(),
            instances: Default::default(),
        }
    }

    fn fresh<T: Clone>(
        &self,
        map: &std::sync::Mutex<HashMap<String, (Instant, T)>>,
        key: &str,
    ) -> Option<T> {
        let guard = map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(key)
            .filter(|(at, _)| at.elapsed() < self.ttl)
            .map(|(_, value)| value.clone())
    }

    fn store<T>(map: &std::sync::Mutex<HashMap<String, (Instant, T)>>, key: &str, value: T) {
        map.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.to_string(), (Instant::now(), value));
    }

    // Lifecycle listings can be requested while holding the chat listing lock.
    async fn refresh_lock(&self, id: &str, lifecycle: bool) -> tokio::sync::OwnedMutexGuard<()> {
        let lock = self
            .refresh
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry((id.to_owned(), lifecycle))
            .or_default()
            .clone();
        lock.lock_owned().await
    }

    async fn served_models(
        &self,
        ctx: &CallContext,
        ep: &EndpointEntry,
    ) -> Option<Arc<Vec<String>>> {
        if let Some(hit) = self.fresh(&self.served, &ep.id) {
            return hit;
        }
        let _refresh = self.refresh_lock(&ep.id, false).await;
        if let Some(hit) = self.fresh(&self.served, &ep.id) {
            return hit;
        }
        let listed = if let Some(discovery) = &ep.discovery {
            discovery.list_models(ctx).await.ok().map(|models| {
                models
                    .into_iter()
                    .filter(|m| m.supports_chat || !m.supports_embeddings)
                    .map(|m| m.id)
                    .collect::<Vec<_>>()
            })
        } else if ep.lifecycle.is_some() {
            self.instances(ctx, ep)
                .await
                .map(|instances| instances.iter().map(|i| i.id.clone()).collect())
        } else {
            None
        };
        let listed = listed.map(Arc::new);
        if !ctx.cancel.is_cancelled() {
            Self::store(&self.served, &ep.id, listed.clone());
        }
        listed
    }

    async fn instances(
        &self,
        ctx: &CallContext,
        ep: &EndpointEntry,
    ) -> Option<Arc<Vec<LocalModelInstance>>> {
        if let Some(hit) = self.fresh(&self.instances, &ep.id) {
            return hit;
        }
        let _refresh = self.refresh_lock(&ep.id, true).await;
        if let Some(hit) = self.fresh(&self.instances, &ep.id) {
            return hit;
        }
        let listed = match &ep.lifecycle {
            Some(lifecycle) => lifecycle.list_models(ctx).await.ok().map(Arc::new),
            None => None,
        };
        if !ctx.cancel.is_cancelled() {
            Self::store(&self.instances, &ep.id, listed.clone());
        }
        listed
    }

    fn invalidate(&self, ep_id: &str) {
        self.served
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(ep_id);
        self.instances
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(ep_id);
    }
}

/// Routes chat, embeddings, rerank, token counting, batch, model discovery and
/// pass-through calls to registered endpoints. Build one with [`Client::builder`]; cloning is
/// cheap and shares everything.
///
/// Chat calls run through the interceptor chain, then the router. With
/// [`RoutingPolicy::Pinned`] the router calls one endpoint. With [`RoutingPolicy::Smart`] it
/// lists the endpoints that serve the model (or takes the context's fallback chain), applies
/// the ZDR, local and PII constraints, orders them by the strategy, and tries them in order,
/// moving on after a retryable error, a failover-allowed error or a model-not-found error.
/// Other calls go to a single endpoint and run under the same cancellation, budget and
/// concurrency stages as chat, but not under retry or custom interceptors.
#[derive(Clone)]
pub struct Client {
    attempt_sink: Option<AttemptSink>,
    endpoints: Arc<BTreeMap<String, EndpointEntry>>,
    interceptors: Arc<Vec<Arc<dyn Interceptor>>>,
    router: Arc<EndpointRouter>,
    catalog: Arc<Catalog>,
    /// Context windows learned from the providers, shared with the router.
    windows: Arc<ObservedWindows>,
    ewma: Arc<EwmaTracker>,
    /// The chain's cancellation, budget and concurrency stages, applied to non-chat calls too.
    guard: CallGuard,
    /// Background responses submitted through this client that have not been seen to stop,
    /// by endpoint and response id, with what settles their cost when they do.
    background: Arc<Mutex<HashMap<(String, String), PendingBackground>>>,
}

/// What a background response holds against the budget until it stops.
enum Hold {
    /// An admitted attempt, settled with the final usage (attempt accounting).
    Attempt(Box<Attempt>),
    /// A budget reservation, settled with the final cost.
    Budget(Box<Reservation>),
    None,
}

/// A background response this client submitted and has not seen stop.
struct PendingBackground {
    hold: Hold,
    model: String,
    window: CompletionWindow,
    input_estimate: u64,
    billable: bool,
}

/// Settles `pending` (or, for a response this client did not submit, only prices it) for a
/// background response that stopped as `state` with `usage`: the completion window is
/// recorded on the usage when the response ran at that window's price, missing counts of an
/// answered response are estimated, and the cost is filled from the catalog.
#[allow(clippy::too_many_arguments)]
fn settle_background(
    router: &EndpointRouter,
    pending: Option<PendingBackground>,
    billable: bool,
    window: Option<CompletionWindow>,
    state: BackgroundState,
    usage: &mut Usage,
    meta: &ResponseMeta,
    generated: u64,
) {
    let window = pending.as_ref().map(|p| p.window).or(window);
    // Discounted windows run on Standard, which OpenAI reports as `default`.
    if let Some(window) = window.filter(|w| *w != CompletionWindow::Soonest)
        && usage.service_tier.as_deref().is_none_or(|t| t == "default")
    {
        usage.completion_window = Some(window.as_str().into());
    }
    let answered = matches!(
        state,
        BackgroundState::Completed | BackgroundState::Incomplete
    );
    let (hold, model, input, billable) = match pending {
        Some(p) => (p.hold, p.model, p.input_estimate, p.billable),
        None => (Hold::None, meta.resolved_model.clone(), 0, billable),
    };
    let mut reservation = None;
    match hold {
        Hold::Attempt(mut attempt) => {
            if answered {
                attempt.success(usage, meta, generated);
            } else {
                let outcome = if state == BackgroundState::Cancelled {
                    AttemptOutcome::Cancelled
                } else {
                    AttemptOutcome::Failed
                };
                attempt.stopped(outcome, usage, &meta.provider_request_id);
            }
        }
        Hold::Budget(r) => reservation = Some(*r),
        Hold::None => {}
    }
    let measured = !usage.missing();
    if answered {
        usage.estimate_missing(input, generated.div_ceil(4));
    }
    if answered || measured {
        router.fill_cost(!billable, usage, &meta.resolved_model, &model);
    }
    if let Some(r) = reservation {
        // As for chat: the reported cost, else nothing for a response that ended without an
        // answer or any usage.
        let cost = if answered || measured {
            r.cost_of(usage)
        } else {
            0
        };
        r.settle(cost);
    }
}

/// Cancellation, budget and concurrency for calls that do not go through the chat chain
/// (embeddings, rerank, token counting and batch submission).
#[derive(Clone, Default)]
struct CallGuard {
    cancellation: bool,
    budget: Option<Arc<BudgetGuardInterceptor>>,
    concurrency: Option<Arc<ConcurrencyLimitInterceptor>>,
}

/// Bound the entire operation, including any time spent selecting a route or queuing.
async fn guarded<T>(
    ctx: &CallContext,
    operation: &'static str,
    call: impl std::future::Future<Output = Result<T, LlmError>>,
) -> Result<T, LlmError> {
    let start = Instant::now();
    let deadline = async {
        if let Some(end) = ctx.deadline {
            tokio::time::sleep_until(end.into()).await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    if ctx.deadline.is_some_and(|d| d <= start) {
        return Err(LlmError::Cancelled);
    }
    let result = tokio::select! {
        biased;
        _=ctx.cancel.cancelled()=>Err(LlmError::Cancelled),
        _=deadline=>Err(LlmError::Cancelled),
        result=call=>result,
    };
    tracing::debug!(
        operation,
        elapsed_ms = start.elapsed().as_millis() as u64,
        success = result.is_ok(),
        "SDK call finished"
    );
    result
}

/// Refuses a private-network `base_url` for a runtime registered with its loopback-only
/// builder, naming the `_trusted` builder and the policy that allows that one host. Other
/// URLs pass through: loopback is allowed, and any other host fails when a request is sent.
#[cfg(feature = "local")]
fn loopback_runtime_url(builder: &str, base_url: &str) -> Result<(), LlmError> {
    if TrustedHostPolicy::localhost_only()
        .validate_url(base_url)
        .is_ok()
        || !crate::transport::is_local_network_url(base_url)
    {
        return Ok(());
    }
    let policy = if base_url
        .trim_start()
        .to_ascii_lowercase()
        .starts_with("http://")
    {
        "for_local_runtime"
    } else {
        "for_base_url"
    };
    Err(LlmError::invalid_request(format!(
        "`{base_url}` is a local-network address, but `{builder}` only allows loopback hosts; \
         register it with `{builder}_trusted` and `TrustedHostPolicy::{policy}(\"{base_url}\")?` \
         to allow that host"
    )))
}

fn bounded_stream<T: Send + 'static>(
    ctx: &CallContext,
    mut inner: BoxStream<'static, Result<T, LlmError>>,
) -> BoxStream<'static, Result<T, LlmError>> {
    let ctx = ctx.clone();
    Box::pin(async_stream::stream! {
        loop{
            match guarded(&ctx,"stream.next",async{Ok(inner.next().await)}).await{
                Ok(Some(Ok(item)))=>yield Ok(item),
                Ok(Some(Err(error)))|Err(error)=>{drop(inner);yield Err(error);break;}
                Ok(None)=>break,
            }
        }
    })
}

impl CallGuard {
    /// Runs `call` after taking a concurrency slot and reserving `quote` (when given), and
    /// settles the reservation with `cost` of the result.
    async fn run<T>(
        &self,
        ctx: &CallContext,
        quote: Option<BudgetQuote>,
        call: impl std::future::Future<Output = Result<T, LlmError>>,
        cost: impl FnOnce(&T, &Reservation) -> u64,
    ) -> Result<T, LlmError> {
        if ctx.cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        let reservation = match (&self.budget, &quote) {
            (Some(budget), Some(quote)) => Some(budget.reserve(ctx, quote)?),
            _ => None,
        };
        let _permit = match &self.concurrency {
            Some(limit) => Some(limit.acquire(ctx).await?),
            None => None,
        };
        let result = if self.cancellation {
            tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => Err(LlmError::Cancelled),
                res = call => res,
            }
        } else {
            call.await
        };
        if let Some(reservation) = reservation {
            let spent = match &result {
                Ok(value) => cost(value, &reservation),
                Err(err) => err
                    .provenance()
                    .and_then(|p| p.usage.as_ref())
                    .map_or(0, |usage| reservation.cost_of(usage)),
            };
            reservation.settle(spent);
        }
        result
    }

    fn budget_applies(&self, ctx: &CallContext) -> bool {
        self.budget.as_ref().is_some_and(|b| b.has_cap()) || ctx.budget_cap_microdollars.is_some()
    }
}

impl Client {
    /// A builder with no endpoints and the default interceptors. Same as
    /// [`ClientBuilder::new`].
    pub fn builder() -> ClientBuilder {
        ClientBuilder::new()
    }

    /// The registered endpoints, keyed by id.
    pub fn endpoints(&self) -> &BTreeMap<String, EndpointEntry> {
        &self.endpoints
    }

    /// The model catalog used for routing, pricing and capability lookups: the one given to
    /// [`ClientBuilder::with_catalog`], or [`Catalog::builtin`].
    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.catalog
    }

    /// The latency and failure tracker that smart routing ranks endpoints by. Chat calls
    /// record their outcomes in it.
    pub fn ewma(&self) -> &Arc<EwmaTracker> {
        &self.ewma
    }

    /// The budget guard in this client's chain, if any (present by default).
    pub fn budget(&self) -> Option<&Arc<BudgetGuardInterceptor>> {
        self.guard.budget.as_ref()
    }

    /// What `endpoint`'s chat adapter reports for `model`, or `None` if the endpoint is
    /// unknown, has no chat, or does not know the model.
    ///
    /// The context window is lowered to the one the client has observed for the model on this
    /// endpoint, see
    /// [`observe_context_window`](Self::observe_context_window).
    pub fn capabilities(&self, endpoint: &str, model: &str) -> Option<ModelCapabilities> {
        if !self.accepts_model(endpoint, model) {
            return None;
        }
        self.endpoints
            .get(endpoint)
            .and_then(|e| {
                if e.declared_models.is_empty() {
                    e.chat.as_ref()?.capabilities(model)
                } else {
                    e.declared_models.get(model).cloned()
                }
            })
            .map(|caps| self.with_observed_window(endpoint, model, caps))
    }

    /// Whether the configured model inventory allows this endpoint and model.
    pub fn accepts_model(&self, id: &str, model: &str) -> bool {
        self.endpoints
            .get(id)
            .is_some_and(|ep| self.router.accepts_model(ep, model))
    }

    fn with_observed_window(
        &self,
        endpoint: &str,
        model: &str,
        mut caps: ModelCapabilities,
    ) -> ModelCapabilities {
        caps.context_window = self
            .windows
            .cap(&self.catalog, endpoint, model, Some(caps.context_window))
            .unwrap_or(caps.context_window);
        // An alias such as `claude-fable` names no version the adapter could read; the
        // catalog knows which model it stands for.
        caps.preserved_thinking |= self
            .catalog
            .resolve(model)
            .is_some_and(|entry| entry.capabilities.preserved_thinking);
        // Only the Messages API and InvokeModel take them in place; Converse never does.
        if self.endpoints.get(endpoint).is_some_and(|e| {
            matches!(
                e.protocol,
                WireProtocol::AnthropicMessages | WireProtocol::BedrockInvoke
            )
        }) {
            caps.mid_conversation_system |= self
                .catalog
                .resolve(model)
                .is_some_and(|entry| entry.capabilities.mid_conversation_system);
        }
        caps
    }

    /// The context window of `model` on `endpoint` in tokens: the catalog's, lowered to any
    /// window observed for it there, or `None` when neither is known.
    pub fn context_window(&self, endpoint: &str, model: &str) -> Option<u64> {
        let catalog = self
            .catalog
            .resolve(model)
            .map(|e| e.capabilities.context_window);
        self.windows.cap(&self.catalog, endpoint, model, catalog)
    }

    /// Records that `model` has a context window of `window` tokens on `endpoint`, as a
    /// provider reported. A window is only ever lowered: a figure at or above the one in force
    /// (the catalog's, or an earlier observation) changes nothing, and neither does one under
    /// 1,024 tokens. Returns whether the window changed.
    ///
    /// The observation is for that endpoint only: the same model on another endpoint keeps its
    /// own window. It lasts as long as this client and its clones. It survives a refresh or
    /// rediscovery of the catalog and of endpoint listings: it is applied on top of them, in
    /// [`context_window`](Self::context_window), [`capabilities`](Self::capabilities), the
    /// listings of [`list_models`](Self::list_models) and
    /// [`list_local_models`](Self::list_local_models), local routing and the gateway's model
    /// list. The model is keyed by the catalog's canonical id, so an alias shares its window.
    ///
    /// The client calls this itself when a chat call fails with a
    /// [`LlmError::ContextOverflow`] that carries a limit and names its endpoint, unless
    /// [`ClientBuilder::with_context_window_learning`] turned that off.
    pub fn observe_context_window(&self, endpoint: &str, model: &str, window: u64) -> bool {
        self.windows.observe(&self.catalog, endpoint, model, window)
    }

    /// The window observed for `model` on `endpoint`, if any. See
    /// [`observe_context_window`](Self::observe_context_window).
    pub fn observed_context_window(&self, endpoint: &str, model: &str) -> Option<u64> {
        self.windows.get(&self.catalog, endpoint, model)
    }

    /// Every observed window as `(endpoint id, model id, tokens)`, in id order.
    pub fn observed_context_windows(&self) -> Vec<(String, String, u64)> {
        let mut all: Vec<_> = self
            .windows
            .map()
            .iter()
            .map(|((endpoint, model), v)| (endpoint.clone(), model.clone(), *v))
            .collect();
        all.sort();
        all
    }

    /// Forgets the window observed for `model` on `endpoint`. Returns whether there was one.
    pub fn clear_observed_context_window(&self, endpoint: &str, model: &str) -> bool {
        self.windows
            .map()
            .remove(&ObservedWindows::key(&self.catalog, endpoint, model))
            .is_some()
    }

    /// Forgets every observed window.
    pub fn clear_observed_context_windows(&self) {
        self.windows.map().clear();
    }

    /// Learns the window from a context-overflow error that reports one and names the endpoint
    /// that refused. An error without an endpoint is not learned from, rather than guessed at.
    fn learn_window(&self, requested_model: &str, err: &LlmError) {
        if !self.windows.learn {
            return;
        }
        let LlmError::ContextOverflow {
            limit: Some(limit),
            provenance,
            ..
        } = err
        else {
            return;
        };
        let Some(endpoint) = provenance.endpoint.as_deref() else {
            return;
        };
        // A route (`route:cheapest`) names no model; the error's own model does.
        let model = provenance.model.as_deref().unwrap_or(requested_model);
        if !model.starts_with("route:") {
            self.observe_context_window(endpoint, model, *limit);
        }
    }

    /// What `endpoint`'s batch adapter supports for `model`, or `None` if the endpoint is
    /// unknown or has no batch support.
    pub fn batch_capabilities(&self, endpoint: &str, model: &str) -> Option<BatchCapabilities> {
        self.endpoints
            .get(endpoint)
            .and_then(|e| e.batch.as_ref())
            .map(|b| b.batch_capabilities(model))
    }

    /// Whether `endpoint` is registered and can count tokens.
    pub fn supports_token_counting(&self, endpoint: &str) -> bool {
        self.endpoints
            .get(endpoint)
            .is_some_and(|e| e.token_count.is_some())
    }

    /// Runs a chat call through the interceptor chain and the router.
    ///
    /// `req.model` may be a model id, a model with a routing suffix (`<model>:nitro`,
    /// `:floor`, `:local`, `:zdr`) or a virtual route (`route:*`); suffixes and routes are
    /// resolved before anything is sent. The response's `meta` names the endpoint and model
    /// that answered.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] for an unknown pinned endpoint or a request the adapter
    /// rejects, [`LlmError::UnsupportedCapability`] when no endpoint serves the model under
    /// the routing constraints, [`LlmError::ContentFiltered`] when the PII policy blocks the
    /// request, [`LlmError::QuotaExceeded`] when a budget cap would be exceeded, and otherwise
    /// the last candidate's error.
    pub async fn chat(
        &self,
        ctx: &CallContext,
        req: ChatRequest,
    ) -> Result<ChatResponse, LlmError> {
        let model = req.model.clone();
        let result = guarded(ctx, "chat", async {
            reject_background(&req)?;
            let next = Next::new(&self.interceptors, self.router.as_ref());
            crate::accounting::scope(
                self.attempt_sink.as_ref(),
                self.guard.budget.as_ref(),
                next.run_chat(ctx, req),
            )
            .await
        })
        .await;
        if let Err(err) = &result {
            self.learn_window(&model, err);
        }
        result
    }

    /// Describe the eligible targets, in order, with their current prices and health.
    /// Uses the same discovery and placement policy as [`Self::preview_chat_targets`].
    /// Quotes do not imply admission and cannot predict adapter-specific degradation.
    pub async fn explain_chat(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<Vec<ChatRoutePreview>, LlmError> {
        let targets = self.preview_chat_targets(ctx, req).await?;
        let mut routed = req.clone();
        let mut report = Vec::with_capacity(targets.len());
        for (endpoint, model) in targets {
            let ep = &self.router.endpoints[&endpoint];
            routed.model.clone_from(&model);
            let (price_source, quote) = self.router.attempt_quote(ep, &routed);
            let reservation_microdollars = match &quote.price {
                CallPrice::Free => Some(0),
                CallPrice::Unknown => None,
                CallPrice::Priced(price) => Some(quote.upper_amount(price)),
            };
            report.push(ChatRoutePreview {
                metrics: self.router.ewma.metrics(&endpoint, &model).await,
                endpoint,
                model,
                protocol: ep.protocol,
                price_source,
                reservation_microdollars,
                local: ep.local,
                zdr: ep.zdr,
            });
        }
        Ok(report)
    }

    /// Preview eligible SDK chat targets in dispatch order, after discovery and cooldowns.
    /// Excludes occasional exploration of unmeasured routes. May refresh inventory. Does not invoke interceptors, reserve funds or send a prompt.
    pub async fn preview_chat_targets(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<Vec<(String, String)>, LlmError> {
        guarded(ctx, "route preview", async {
            reject_background(req)?;
            let targets = self.router.resolve_targets(ctx, req, true).await?;
            self.router.skip_cooling(targets)
        })
        .await
    }

    /// Runs a streaming chat call, routed like [`chat`](Self::chat).
    ///
    /// Failover and retries happen only before the first event. The stream always ends with
    /// exactly one `MessageEnd` or one error; a stream that stops early yields
    /// [`LlmError::Transient`] rather than ending silently.
    pub async fn chat_stream(
        &self,
        ctx: &CallContext,
        req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError> {
        let model = req.model.clone();
        let result = guarded(ctx, "chat_stream", async {
            reject_background(&req)?;
            let next = Next::new(&self.interceptors, self.router.as_ref());
            // Outermost guard: covers streams produced or replaced by interceptors (VCR replay)
            // as well as the router's own.
            crate::accounting::scope(
                self.attempt_sink.as_ref(),
                self.guard.budget.as_ref(),
                next.run_chat_stream(ctx, req),
            )
            .await
        })
        .await;
        if let Err(err) = &result {
            self.learn_window(&model, err);
        }
        result.map(|inner| ensure_terminal_event(bounded_stream(ctx, inner)))
    }

    /// Embeds `req.inputs` on one endpoint: the pinned one, or under smart routing the first
    /// fallback-chain entry (else the first endpoint in id order) that serves embeddings and
    /// meets the ZDR, local and PII constraints. No failover. Inputs are scanned under the PII
    /// policy; a local endpoint's cost is reported as 0.
    pub async fn embed(
        &self,
        ctx: &CallContext,
        mut req: EmbeddingRequest,
    ) -> Result<EmbeddingResponse, LlmError> {
        guarded(ctx, "embed", async {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            if req.dimensions == Some(0) {
                return Err(LlmError::invalid_request(
                    "embedding dimensions must be positive",
                ));
            }
            let pii = self.router.pii_constraint("embeddings", || {
                let mut hits = Vec::new();
                for text in &req.inputs {
                    PiiScanner::scan_text(text, &mut hits);
                }
                hits
            })?;
            let (entry, model) = self.router.resolve_single_target(
                ctx,
                pii,
                "embeddings",
                "embeddings ",
                &req.model,
                |e, _, _| e.embeddings.is_some(),
            )?;
            let embed_impl = entry.embeddings.as_ref().ok_or_else(|| {
                LlmError::unsupported("embeddings", entry.id.clone(), model.clone())
            })?;
            let quote = BudgetQuote::new(
                target_price(&self.catalog, Some(entry), &model),
                estimate_text_tokens(req.inputs.iter().map(String::as_str)),
                0,
            );
            req.model = model;
            let estimate = quote.input_tokens;
            let expected = req.inputs.len();
            let width = req.dimensions;
            let mut resp = self
                .guard
                .run(
                    ctx,
                    Some(quote),
                    async {
                        let mut response =
                            embed_impl.embed(ctx, req).await.map_err(|mut err| {
                                if let Some(usage) =
                                    err.provenance_mut().and_then(|p| p.usage.as_mut())
                                {
                                    usage.estimate_missing(estimate, 0);
                                }
                                err
                            })?;
                        response.usage.estimate_missing(estimate, 0);
                        crate::protocols::check_embedding_response(&response, expected, width)?;
                        Ok(response)
                    },
                    |resp, r| r.cost_of(&resp.usage),
                )
                .await?;
            if !entry.billable() && resp.usage.cost_microdollars.is_none() {
                resp.usage.cost_microdollars = Some(0);
            }
            Ok(resp)
        })
        .await
    }

    /// Reranks `req.documents` against `req.query` on one endpoint, chosen like
    /// [`embed`](Self::embed). The query and documents are scanned under the PII policy.
    pub async fn rerank(
        &self,
        ctx: &CallContext,
        mut req: RerankRequest,
    ) -> Result<RerankResponse, LlmError> {
        guarded(ctx, "rerank", async {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            let pii = self.router.pii_constraint("rerank", || {
                let mut hits = Vec::new();
                PiiScanner::scan_text(&req.query, &mut hits);
                for doc in &req.documents {
                    PiiScanner::scan_text(doc, &mut hits);
                }
                hits
            })?;
            let (entry, model) = self.router.resolve_single_target(
                ctx,
                pii,
                "rerank",
                "rerank ",
                &req.model,
                |e, _, _| e.rerank.is_some(),
            )?;
            let rerank_impl = entry
                .rerank
                .as_ref()
                .ok_or_else(|| LlmError::unsupported("rerank", entry.id.clone(), model.clone()))?;
            let quote = BudgetQuote::new(
                target_price(&self.catalog, Some(entry), &model),
                estimate_text_tokens(
                    std::iter::once(req.query.as_str())
                        .chain(req.documents.iter().map(String::as_str)),
                ),
                0,
            );
            req.model = model;
            let estimate = quote.input_tokens;

            let mut resp = self
                .guard
                .run(
                    ctx,
                    Some(quote),
                    async {
                        let mut response = rerank_impl.rerank(ctx, req).await?;

                        response.usage.estimate_missing(estimate, 0);
                        Ok(response)
                    },
                    |resp, r| r.cost_of(&resp.usage),
                )
                .await?;
            if !entry.billable() && resp.usage.cost_microdollars.is_none() {
                resp.usage.cost_microdollars = Some(0);
            }
            Ok(resp)
        })
        .await
    }

    /// Counts the tokens of `req.input` on one endpoint, chosen like [`embed`](Self::embed).
    /// Nothing is reserved against the budget, since counting is free.
    pub async fn count_tokens(
        &self,
        ctx: &CallContext,
        mut req: TokenCountRequest,
    ) -> Result<TokenCountResponse, LlmError> {
        guarded(ctx, "count_tokens", async {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            let pii = self
                .router
                .pii_constraint("count_tokens", || match &req.input {
                    TokenCountInput::Chat(chat_req) => PiiScanner::scan_request(chat_req),
                    TokenCountInput::Text { text } => {
                        let mut h = Vec::new();
                        PiiScanner::scan_text(text, &mut h);
                        h
                    }
                    other => {
                        let mut h = Vec::new();
                        PiiScanner::scan_text(
                            &serde_json::to_string(other).unwrap_or_default(),
                            &mut h,
                        );
                        h
                    }
                })?;
            let (entry, model) = self.router.resolve_single_target(
                ctx,
                pii,
                "token_count",
                "token_count ",
                &req.model,
                |e, _, _| e.token_count.is_some(),
            )?;
            let tc_impl = entry.token_count.as_ref().ok_or_else(|| {
                LlmError::unsupported("token_count", entry.id.clone(), model.clone())
            })?;
            req.model = model.clone();
            if let TokenCountInput::Chat(ref mut chat_req) = req.input {
                chat_req.model = model;
            }
            // Counting tokens is free, so nothing is reserved.
            self.guard
                .run(ctx, None, tc_impl.count_tokens(ctx, req), |_, _| 0)
                .await
        })
        .await
    }

    /// Submits a batch job to one endpoint, chosen like [`embed`](Self::embed); with ZDR
    /// required, only batch adapters that are ZDR-compatible for the model qualify.
    ///
    /// Every row is scanned under the PII policy. A JSONL file is read once, row by row, into a
    /// private temporary copy that is what gets checked, priced and submitted; an endpoint that
    /// takes files receives that copy, so the rows are never all in memory. Input at an
    /// external URI cannot be scanned: under [`PiiPolicy::Block`] it is refused, and under the
    /// pin policies it is treated as containing PII. When a budget cap applies, the batch is
    /// priced at the full non-batch rate (each row's prompt plus its maximum output) and that
    /// amount is recorded as spent, because the real cost is known only when the job ends.
    pub async fn submit_batch(
        &self,
        ctx: &CallContext,
        req: BatchSubmitRequest,
    ) -> Result<BatchJob, LlmError> {
        guarded(ctx, "submit_batch", self.submit_selected_batch(ctx, req)).await
    }

    async fn submit_selected_batch(
        &self,
        ctx: &CallContext,
        mut req: BatchSubmitRequest,
    ) -> Result<BatchJob, LlmError> {
        if ctx.cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        let mut file = match &req.input {
            BatchInput::JsonlPath { path } => Some(
                BatchFile::read(ctx, path, self.router.pii_policy != PiiPolicy::Disabled).await?,
            ),
            _ => None,
        };
        let pii = self.batch_pii_constraint(&req, file.as_ref())?;
        let (entry, model) = self.router.resolve_single_target(
            ctx,
            pii,
            "batch",
            "batch ",
            &req.model,
            |entry, base, need_zdr| {
                entry
                    .batch
                    .as_ref()
                    .is_some_and(|b| !need_zdr || b.batch_capabilities(base).zdr_compatible)
            },
        )?;
        let batch = self.batch_impl(&entry.id)?;
        if !model.is_empty() {
            req.model = model;
        }
        let tokens = match (&file, &req.input) {
            (Some(file), _) => Some(file.tokens),
            (None, BatchInput::Inline { items }) => Some(items.iter().fold(
                BatchTokens::default(),
                |mut tokens, item| {
                    tokens.add(&item.request);
                    tokens
                },
            )),
            _ => None,
        };
        if let Some(file) = &mut file {
            if !file.ids_ok {
                return Err(LlmError::invalid_request(
                    "missing or duplicate batch row ID",
                ));
            }
            if file.models.iter().any(|m| *m != req.model) {
                return Err(LlmError::invalid_request(
                    "batch contains a different model",
                ));
            }
            // The snapshot goes to the endpoint as a file when it takes files, so it is never
            // held in memory; otherwise its rows go inline. Either way every row carries the
            // model.
            req.input = if batch.batch_capabilities(&req.model).supports_file_upload {
                file.set_models(&req.model).await?;
                BatchInput::JsonlPath {
                    path: file.snapshot.as_path().to_path_buf(),
                }
            } else {
                BatchInput::Inline {
                    items: load_jsonl_items(file.snapshot.as_path(), &req.model).await?,
                }
            };
        }
        if let BatchInput::Inline { items } = &mut req.input {
            let mut ids = std::collections::HashSet::new();
            for row in items {
                if row.custom_id.is_empty() || !ids.insert(&row.custom_id) {
                    return Err(LlmError::invalid_request(
                        "missing or duplicate batch row ID",
                    ));
                }
                if row.request.background.is_some() {
                    return Err(LlmError::invalid_request(
                        "batch rows cannot be background responses",
                    ));
                }
                if !row.request.model.is_empty() && row.request.model != req.model {
                    return Err(LlmError::invalid_request(
                        "batch contains a different model",
                    ));
                }
                row.request.model.clone_from(&req.model);
            }
        }
        let quote = if self.guard.budget_applies(ctx) {
            Some(self.batch_quote(entry, &req.model, tokens)?)
        } else {
            None
        };
        // A batch's real cost is only known when it completes, so its reservation is kept as
        // its spend.
        self.guard
            .run(ctx, quote, batch.submit_batch(ctx, req), |job, r| {
                if job.reused { 0 } else { r.reserved() }
            })
            .await
    }

    /// Prices a whole batch at the full (non-batch) rate: every row's prompt plus its maximum
    /// output. `tokens` is `None` for input that cannot be read, such as an external URI.
    fn batch_quote(
        &self,
        entry: &EndpointEntry,
        model: &str,
        tokens: Option<BatchTokens>,
    ) -> Result<BudgetQuote, LlmError> {
        // An external URI, or an input kind this version does not know, cannot be priced.
        let tokens = tokens.ok_or_else(|| {
            LlmError::invalid_request("external batch quantity cannot be verified under a budget")
        })?;
        let max_output = self
            .catalog
            .resolve(model)
            .map(|c| c.capabilities.max_output_tokens)
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_RESERVED_OUTPUT_TOKENS);
        Ok(BudgetQuote::new(
            target_price(&self.catalog, Some(entry), model),
            tokens.input,
            tokens
                .output
                .saturating_add(tokens.uncapped_rows.saturating_mul(max_output)),
        ))
    }

    /// Applies the PII policy to every row of a batch. A JSONL file was scanned as
    /// [`BatchFile::read`] copied it; an external URI cannot be inspected, so under an active policy it is treated as if it
    /// contained PII (rejected by `Block`, pinned by the pin policies).
    fn batch_pii_constraint(
        &self,
        req: &BatchSubmitRequest,
        file: Option<&BatchFile>,
    ) -> Result<PiiConstraint, LlmError> {
        if self.router.pii_policy == PiiPolicy::Disabled {
            return Ok(PiiConstraint::default());
        }
        if let Some(file) = file {
            return self.router.pii_constraint("batch", || file.pii.clone());
        }
        let items: &[BatchItem] = match &req.input {
            BatchInput::Inline { items } => items,
            // An external URI, or an input kind this version does not know, cannot be scanned.
            _ => {
                return match self.router.pii_policy {
                    PiiPolicy::Block => Err(LlmError::ContentFiltered {
                        message: "batch input at an external URI cannot be scanned under PiiPolicy::Block".into(),
                        provenance: Default::default(),
                    }),
                    PiiPolicy::PinToLocalOnly => Ok(PiiConstraint {
                        force_local: true,
                        force_zdr: false,
                    }),
                    PiiPolicy::PinToLocalOrZdr => Ok(PiiConstraint {
                        force_local: false,
                        force_zdr: true,
                    }),
                    PiiPolicy::Disabled => Ok(PiiConstraint::default()),
                };
            }
        };
        self.router.pii_constraint("batch", || {
            let mut hits = Vec::new();
            for item in items {
                for kind in PiiScanner::scan_request(&item.request) {
                    if !hits.contains(&kind) {
                        hits.push(kind);
                    }
                }
            }
            hits
        })
    }

    /// The current state of batch `job_id` on `endpoint`.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] for an unknown endpoint and
    /// [`LlmError::UnsupportedCapability`] if it has no batch support, as for every
    /// per-endpoint method below.
    pub async fn batch_status(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        job_id: &str,
    ) -> Result<BatchJob, LlmError> {
        guarded(ctx, "batch_status", async {
            self.batch_impl(endpoint)?.batch_status(ctx, job_id).await
        })
        .await
    }

    /// Asks `endpoint` to cancel batch `job_id` and returns the job's state afterwards.
    pub async fn cancel_batch(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        job_id: &str,
    ) -> Result<BatchJob, LlmError> {
        guarded(ctx, "cancel_batch", async {
            self.batch_impl(endpoint)?.cancel_batch(ctx, job_id).await
        })
        .await
    }

    /// Streams the per-row outcomes of finished batch `job_id` on `endpoint`.
    pub async fn stream_batch_results(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        job_id: &str,
    ) -> Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError> {
        guarded(ctx, "stream_batch_results", async {
            self.batch_impl(endpoint)?
                .stream_batch_results(ctx, job_id)
                .await
        })
        .await
        .map(|inner| bounded_stream(ctx, inner))
    }

    /// Check a result stream against the custom IDs from the submission manifest. Retain
    /// that manifest across restarts. Consume through EOF to detect any missing row.
    pub async fn stream_batch_results_checked(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        job_id: &str,
        expected: impl IntoIterator<Item = String>,
    ) -> Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError> {
        let mut pending = std::collections::BTreeSet::new();
        for id in expected {
            if id.trim().is_empty() || !pending.insert(id) {
                return Err(LlmError::invalid_request(
                    "invalid or duplicate submitted ID",
                ));
            }
        }
        let mut rows = self.stream_batch_results(ctx, endpoint, job_id).await?;
        Ok(Box::pin(async_stream::try_stream! {
            while let Some(row) = rows.next().await {
                let row = row?;
                if !pending.remove(&row.custom_id) {
                    Err(LlmError::transient("unexpected or duplicate batch output ID"))?;
                }
                yield row;
            }
            if !pending.is_empty() {
                Err(LlmError::transient(format!(
                    "batch reconciliation missing {} submitted IDs", pending.len()
                )))?;
            }
        }))
    }

    /// Submits `req` as a background response on one endpoint, chosen like
    /// [`embed`](Self::embed) among the endpoints that serve background responses, and
    /// returns it as first reported, usually [`BackgroundState::Queued`].
    ///
    /// `req.background` gives the completion window and continuation id; `None` keeps the
    /// provider's defaults. The request is scanned under the PII policy. The provider keeps a
    /// background response's data for a while, so a request that must stay on a
    /// zero-retention endpoint is refused.
    ///
    /// The cost is held from submission and settled when this client sees the response stop:
    /// through [`retrieve_background`](Self::retrieve_background),
    /// [`cancel_background`](Self::cancel_background) or a stream's `MessageEnd`, at the
    /// price the provider's usage gives (a 2-hour or 8-hour window's discount included). The
    /// hold is at the undiscounted price. Under attempt accounting the attempt stays open
    /// until then and occupies a receipt slot; a response never seen to stop keeps its hold,
    /// and its attempt ends as abandoned when the last clone of this client is dropped.
    ///
    /// # Errors
    ///
    /// [`LlmError::UnsupportedCapability`] when no eligible endpoint serves background
    /// responses (the OpenAI Responses and Gemini Interactions endpoints do),
    /// [`LlmError::InvalidRequest`] for a discounted window on a tier other than Standard,
    /// and otherwise the errors of [`chat`](Self::chat) for admission and the provider's
    /// answer. Gemini Interactions refuse any window but `soonest` with
    /// [`LlmError::UnsupportedCapability`].
    pub async fn submit_background(
        &self,
        ctx: &CallContext,
        req: ChatRequest,
    ) -> Result<BackgroundResponse, LlmError> {
        guarded(ctx, "submit_background", async {
            let (entry, req) = self.background_target(ctx, req)?;
            let background = self.background_impl(&entry.id)?;
            let (hold, mut out) = self
                .admit_background(
                    ctx,
                    entry,
                    &req,
                    background.submit_background(ctx, req.clone()),
                )
                .await?;
            out.endpoint.clone_from(&entry.id);
            let pending = self.pending_background(entry, &req, hold);
            if out.state.is_terminal() {
                self.price_background(Some(pending), &mut out);
            } else {
                self.park_background(&out.id, &entry.id, pending);
            }
            Ok(out)
        })
        .await
    }

    /// Submits `req` as a streamed background response, chosen and held like
    /// [`submit_background`](Self::submit_background), and returns it as created with its
    /// events. Only the `soonest` completion window can be streamed.
    ///
    /// The response keeps running if the stream stops early: resume it with
    /// [`resume_background_stream`](Self::resume_background_stream) after the last event's
    /// [`sequence_number`](BackgroundEvent::sequence_number), or retrieve it. Its cost is
    /// settled at the stream's `MessageEnd`, or by a later retrieval.
    pub async fn submit_background_stream(
        &self,
        ctx: &CallContext,
        req: ChatRequest,
    ) -> Result<BackgroundStream, LlmError> {
        guarded(ctx, "submit_background_stream", async {
            let (entry, req) = self.background_target(ctx, req)?;
            let background = self.background_impl(&entry.id)?;
            let (hold, mut stream) = self
                .admit_background(
                    ctx,
                    entry,
                    &req,
                    background.submit_background_stream(ctx, req.clone()),
                )
                .await?;
            stream.response.endpoint.clone_from(&entry.id);
            let pending = self.pending_background(entry, &req, hold);
            self.park_background(&stream.response.id, &entry.id, pending);
            stream.events =
                self.settling_events(ctx, &entry.id, &stream.response.id, stream.events);
            Ok(stream)
        })
        .await
    }

    /// The current state of background response `id` on `endpoint`, with its answer once it
    /// has stopped. The first call that sees a response this client submitted stop settles
    /// its cost.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] for an unknown endpoint and
    /// [`LlmError::UnsupportedCapability`] if it has no background support, as for the other
    /// per-endpoint background methods.
    pub async fn retrieve_background(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        id: &str,
    ) -> Result<BackgroundResponse, LlmError> {
        guarded(ctx, "retrieve_background", async {
            let background = self.background_impl(endpoint)?;
            let mut out =
                crate::accounting::detached(background.retrieve_background(ctx, id)).await?;
            self.observe_background(endpoint, id, &mut out);
            Ok(out)
        })
        .await
    }

    /// Asks `endpoint` to cancel background response `id` and returns it as it stands
    /// afterwards, settling its cost once it has stopped. Cancelling a stopped response
    /// again changes nothing.
    pub async fn cancel_background(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        id: &str,
    ) -> Result<BackgroundResponse, LlmError> {
        guarded(ctx, "cancel_background", async {
            let background = self.background_impl(endpoint)?;
            let mut out =
                crate::accounting::detached(background.cancel_background(ctx, id)).await?;
            self.observe_background(endpoint, id, &mut out);
            Ok(out)
        })
        .await
    }

    /// Streams the events of background response `id` on `endpoint` after the provider
    /// event numbered `starting_after` (from the start when `None`). Only a response
    /// submitted with streaming can be streamed. A resumed stream numbers its blocks from
    /// the resume point; retrieve the response for the whole answer. Its `MessageEnd`
    /// settles the cost like a retrieval.
    pub async fn resume_background_stream(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        id: &str,
        starting_after: Option<u64>,
    ) -> Result<BoxStream<'static, Result<BackgroundEvent, LlmError>>, LlmError> {
        guarded(ctx, "resume_background_stream", async {
            let background = self.background_impl(endpoint)?;
            let events = crate::accounting::detached(background.resume_background_stream(
                ctx,
                id,
                starting_after,
            ))
            .await?;
            Ok(self.settling_events(ctx, endpoint, id, events))
        })
        .await
    }

    /// The endpoint and model a background request goes to, with its options filled in.
    fn background_target<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> Result<(&'a EndpointEntry, ChatRequest), LlmError> {
        if ctx.cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        req.background.get_or_insert_with(Default::default);
        let pii = self
            .router
            .pii_constraint("background", || PiiScanner::scan_request(&req))?;
        // The provider keeps a background response's data for a while, so no endpoint
        // qualifies under a zero-retention requirement.
        let (entry, model) = self.router.resolve_single_target(
            ctx,
            pii,
            "background_responses",
            "background ",
            &req.model,
            |entry, _, need_zdr| entry.background.is_some() && !need_zdr,
        )?;
        if !model.is_empty() {
            req.model = model;
        }
        Ok((entry, req))
    }

    fn background_impl(&self, endpoint: &str) -> Result<&Arc<dyn BackgroundModel>, LlmError> {
        let entry = self
            .endpoints
            .get(endpoint)
            .ok_or_else(|| LlmError::invalid_request(format!("unknown endpoint `{endpoint}`")))?;
        entry
            .background
            .as_ref()
            .ok_or_else(|| LlmError::unsupported("background_responses", endpoint.to_string(), ""))
    }

    /// Admits a background submission and runs `call`: as one attempt under attempt
    /// accounting, else against the budget guard. On success the hold stays open for the
    /// response's final cost.
    async fn admit_background<T>(
        &self,
        ctx: &CallContext,
        entry: &EndpointEntry,
        req: &ChatRequest,
        call: impl std::future::Future<Output = Result<T, LlmError>>,
    ) -> Result<(Hold, T), LlmError> {
        if self.attempt_sink.is_some() {
            return crate::accounting::scope(
                self.attempt_sink.as_ref(),
                self.guard.budget.as_ref(),
                async {
                    let attempt = Attempt::begin(
                        ctx,
                        &entry.id,
                        &req.model,
                        entry.background_via_transport,
                        || self.router.attempt_quote(entry, req),
                    )
                    .await?;
                    let attempt = attempt
                        .map(|attempt| attempt.with_model_prices(self.router.model_prices()));
                    let _permit = match &self.guard.concurrency {
                        Some(limit) => Some(limit.acquire(ctx).await?),
                        None => None,
                    };
                    let (attempt, result) = crate::accounting::dispatch(attempt, call).await;
                    match result {
                        Ok(value) => Ok((
                            attempt.map_or(Hold::None, |a| Hold::Attempt(Box::new(a))),
                            value,
                        )),
                        Err(err) => {
                            if let Some(mut attempt) = attempt {
                                attempt.failure(&err);
                            }
                            Err(err)
                        }
                    }
                },
            )
            .await;
        }
        let reservation = match &self.guard.budget {
            Some(budget) => Some(budget.reserve(ctx, &self.router.attempt_quote(entry, req).1)?),
            None => None,
        };
        let _permit = match &self.guard.concurrency {
            Some(limit) => Some(limit.acquire(ctx).await?),
            None => None,
        };
        match call.await {
            Ok(value) => Ok((
                reservation.map_or(Hold::None, |r| Hold::Budget(Box::new(r))),
                value,
            )),
            Err(err) => {
                if let Some(reservation) = reservation {
                    let spent = err
                        .provenance()
                        .and_then(|p| p.usage.as_ref())
                        .map_or(0, |usage| reservation.cost_of(usage));
                    reservation.settle(spent);
                }
                Err(err)
            }
        }
    }

    fn pending_background(
        &self,
        entry: &EndpointEntry,
        req: &ChatRequest,
        hold: Hold,
    ) -> PendingBackground {
        PendingBackground {
            hold,
            model: req.model.clone(),
            window: req
                .background
                .as_ref()
                .map(|b| b.window())
                .unwrap_or_default(),
            input_estimate: estimate_chat_tokens(req),
            billable: entry.billable(),
        }
    }

    /// Keeps `pending` until response `id` on `endpoint` is seen to stop.
    fn park_background(&self, id: &str, endpoint: &str, mut pending: PendingBackground) {
        if let Hold::Attempt(attempt) = &mut pending.hold {
            attempt.park();
        }
        self.background
            .lock()
            .unwrap()
            .insert((endpoint.to_string(), id.to_string()), pending);
    }

    /// Settles background response `id` on `endpoint` once it has stopped, and prices its
    /// usage.
    fn observe_background(&self, endpoint: &str, id: &str, out: &mut BackgroundResponse) {
        out.endpoint = endpoint.to_string();
        if !out.state.is_terminal() {
            return;
        }
        let pending = self
            .background
            .lock()
            .unwrap()
            .remove(&(endpoint.to_string(), id.to_string()));
        if let Some(p) = &pending {
            out.completion_window = out.completion_window.or(Some(p.window));
        }
        self.price_background(pending, out);
    }

    fn price_background(&self, pending: Option<PendingBackground>, out: &mut BackgroundResponse) {
        let entry = self.endpoints.get(&out.endpoint);
        let billable = entry.is_none_or(EndpointEntry::billable);
        let (state, window) = (out.state, out.completion_window);
        match out.response.as_mut() {
            Some(resp) => {
                if let Some(entry) = entry {
                    entry.stamp_geo(&mut resp.usage);
                }
                let generated = output_bytes(resp);
                settle_background(
                    &self.router,
                    pending,
                    billable,
                    window,
                    state,
                    &mut resp.usage,
                    &resp.meta,
                    generated,
                );
            }
            None => settle_background(
                &self.router,
                pending,
                billable,
                window,
                state,
                &mut Usage::default(),
                &ResponseMeta::default(),
                0,
            ),
        }
    }

    /// `events`, settling the response's cost at their `MessageEnd`.
    fn settling_events(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        id: &str,
        mut events: BoxStream<'static, Result<BackgroundEvent, LlmError>>,
    ) -> BoxStream<'static, Result<BackgroundEvent, LlmError>> {
        let registry = self.background.clone();
        let router = self.router.clone();
        let key = (endpoint.to_string(), id.to_string());
        let entry = self.endpoints.get(endpoint);
        let billable = entry.is_none_or(EndpointEntry::billable);
        let billing_geo = entry.and_then(|e| e.billing_geo.clone());
        let settling = async_stream::stream! {
            let mut generated = 0u64;
            while let Some(mut item) = events.next().await {
                if let Ok(ev) = &mut item {
                    generated = generated.saturating_add(ev.event.generated_bytes());
                    if let StreamEvent::MessageEnd { finish_reason, usage, meta } = &mut ev.event {
                        if usage.inference_geo.is_none() {
                            usage.inference_geo.clone_from(&billing_geo);
                        }
                        let pending = registry.lock().unwrap().remove(&key);
                        let state = match finish_reason {
                            connectllm_core::FinishReason::Cancelled => BackgroundState::Cancelled,
                            connectllm_core::FinishReason::Error => BackgroundState::Failed,
                            _ => BackgroundState::Completed,
                        };
                        settle_background(
                            &router, pending, billable, None, state, usage, meta, generated,
                        );
                    }
                }
                yield item;
            }
        };
        bounded_stream(ctx, Box::pin(settling))
    }

    /// The model instances a local runtime at `endpoint` reports, with load state, queue
    /// depth and context window where the runtime gives them.
    pub async fn list_local_models(
        &self,
        ctx: &CallContext,
        endpoint: &str,
    ) -> Result<Vec<LocalModelInstance>, LlmError> {
        guarded(ctx, "list_local_models", async {
            let mut instances = self.lifecycle(endpoint)?.list_models(ctx).await?;
            for inst in &mut instances {
                inst.active_context_window = self.windows.cap(
                    &self.catalog,
                    endpoint,
                    &inst.id,
                    inst.active_context_window,
                );
            }
            Ok(instances)
        })
        .await
    }

    fn enrich_discovered_models(&self, endpoint: &str, models: &mut [DiscoveredModel]) {
        for model in models {
            if let Some(spec) = self.catalog.resolve(&model.id) {
                if model.context_window.is_none() && spec.capabilities.context_window > 0 {
                    model.context_window = Some(spec.capabilities.context_window);
                }
                if model.max_output_tokens.is_none() && spec.capabilities.max_output_tokens > 0 {
                    model.max_output_tokens = Some(spec.capabilities.max_output_tokens);
                }
                if model.supports_tools.is_none() {
                    model.supports_tools =
                        Some(spec.capabilities.tools != CapabilityLevel::Unsupported);
                }
            }
            model.context_window =
                self.windows
                    .cap(&self.catalog, endpoint, &model.id, model.context_window);
        }
    }

    /// Lists the declared inventory when present, otherwise queries live models, enriching missing
    /// capability metadata from [`Self::catalog()`].
    pub async fn list_models(
        &self,
        ctx: &CallContext,
        endpoint: &str,
    ) -> Result<Vec<DiscoveredModel>, LlmError> {
        guarded(ctx, "list_models", async {
            if ctx.cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            let entry = self.endpoints.get(endpoint).ok_or_else(|| {
                LlmError::invalid_request(format!("unknown endpoint `{endpoint}`"))
            })?;
            let fut = async {
                let mut models = if !entry.declared_models.is_empty() {
                    entry
                        .declared_models
                        .iter()
                        .map(|(id, caps)| {
                            let mut model = DiscoveredModel::default();
                            model.id = id.clone();
                            model.supports_chat = entry.chat.is_some();
                            model.supports_embeddings = entry.embeddings.is_some()
                                && caps.embeddings != CapabilityLevel::Unsupported;
                            model.supports_tools = Some(caps.tools != CapabilityLevel::Unsupported);
                            model
                        })
                        .collect()
                } else if let Some(discovery) = &entry.discovery {
                    discovery.list_models(ctx).await?
                } else if let Some(lifecycle) = &entry.lifecycle {
                    lifecycle
                        .list_models(ctx)
                        .await?
                        .into_iter()
                        .map(DiscoveredModel::from_local)
                        .collect()
                } else {
                    return Err(LlmError::unsupported(
                        "model_discovery",
                        endpoint.to_string(),
                        "",
                    ));
                };
                models.retain(|m| self.router.accepts_model(entry, &m.id));
                self.enrich_discovered_models(endpoint, &mut models);
                Ok(models)
            };
            tokio::select! {
                _ = ctx.cancel.cancelled() => Err(LlmError::Cancelled),
                res = fut => res,
            }
        })
        .await
    }

    /// Queries live chat-capable models (`supports_chat == true`) for a single endpoint.
    pub async fn list_chat_models(
        &self,
        ctx: &CallContext,
        endpoint: &str,
    ) -> Result<Vec<DiscoveredModel>, LlmError> {
        Ok(self
            .list_models(ctx, endpoint)
            .await?
            .into_iter()
            .filter(|m| m.supports_chat)
            .collect())
    }

    /// Restrict an automatic gateway chain to models listed by live discovery. A custom
    /// endpoint without discovery relies on its operator's configured capabilities.
    pub async fn filter_discovered_models(
        &self,
        ctx: &CallContext,
        chain: &[(String, String)],
    ) -> Vec<(String, String)> {
        let checks = chain.iter().map(|(id, model)| async move {
            let ep = self.endpoints.get(id)?;
            if !self.router.accepts_model(ep, model) {
                return None;
            }
            if ep.declared_models.is_empty() && ep.discovery.is_none() && ep.lifecycle.is_none()
                || self.router.serves(ctx, ep, model).await
            {
                Some((id.clone(), model.clone()))
            } else {
                None
            }
        });
        futures_util::stream::iter(checks.collect::<Vec<_>>())
            .buffered(8)
            .filter_map(std::future::ready)
            .collect()
            .await
    }

    /// Lists declared inventories and concurrently discovers models on other endpoints with
    /// [`ModelDiscovery`] or [`ModelLifecycle`], isolating per-endpoint errors.
    pub async fn list_all_models(
        &self,
        ctx: &CallContext,
    ) -> BTreeMap<String, Result<Vec<DiscoveredModel>, LlmError>> {
        let endpoint_ids: Vec<String> = self
            .endpoints
            .iter()
            .filter(|(_, entry)| {
                !entry.declared_models.is_empty()
                    || entry.discovery.is_some()
                    || entry.lifecycle.is_some()
            })
            .map(|(id, _)| id.clone())
            .collect();
        let futs = endpoint_ids.into_iter().map(|id| async move {
            let res = self.list_models(ctx, &id).await;
            (id, res)
        });
        futures_util::stream::iter(futs)
            .buffer_unordered(8)
            .collect()
            .await
    }

    /// Asks the local runtime at `endpoint` to load `model`, with a context window of
    /// `context_window` tokens when given and the runtime supports setting one.
    pub async fn load_local_model(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        model: &str,
        context_window: Option<u64>,
    ) -> Result<(), LlmError> {
        guarded(ctx, "load_local_model", async {
            self.lifecycle(endpoint)?
                .load_model(ctx, model, context_window)
                .await
        })
        .await
    }

    /// Asks the local runtime at `endpoint` to unload `model`.
    pub async fn unload_local_model(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        model: &str,
    ) -> Result<(), LlmError> {
        guarded(ctx, "unload_local_model", async {
            self.lifecycle(endpoint)?.unload_model(ctx, model).await
        })
        .await
    }

    /// Sends a pass-through HTTP request to `endpoint`'s own API, signed by the endpoint's
    /// signer. The path is relative to the endpoint's base URL and credential headers cannot be
    /// set (see [`RawHttpEndpoint`](crate::transport::RawHttpEndpoint)). The PII policy and
    /// budget do not apply. A non-2xx status is returned as a response, not an error.
    pub async fn send_raw(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        req: RawHttpRequest,
    ) -> Result<RawHttpResponse, LlmError> {
        guarded(ctx, "send_raw", async {
            self.raw_impl(endpoint)?.send_raw(ctx, req).await
        })
        .await
    }

    /// Like [`send_raw`](Self::send_raw), returning the response body as a stream. A non-2xx
    /// status is returned as a response too, with its status, headers and body (read up to the
    /// transport's response limit) as a one-chunk stream, so a proxy can relay a 400 or a 429
    /// with its `retry-after` unchanged. Failures before a response (connection, timeout,
    /// credentials, cancellation) are errors.
    pub async fn send_raw_stream(
        &self,
        ctx: &CallContext,
        endpoint: &str,
        req: RawHttpRequest,
    ) -> Result<RawHttpStreamResponse, LlmError> {
        guarded(ctx, "send_raw_stream", async {
            let mut response = self.raw_impl(endpoint)?.send_raw_stream(ctx, req).await?;
            response.stream = bounded_stream(ctx, response.stream);
            Ok(response)
        })
        .await
    }

    fn raw_impl(&self, endpoint: &str) -> Result<&Arc<dyn RawTransport>, LlmError> {
        let entry = self
            .endpoints
            .get(endpoint)
            .ok_or_else(|| LlmError::invalid_request(format!("unknown endpoint `{endpoint}`")))?;
        entry
            .raw
            .as_ref()
            .ok_or_else(|| LlmError::unsupported("raw_transport", endpoint.to_string(), ""))
    }

    fn batch_impl(&self, endpoint: &str) -> Result<&Arc<dyn BatchModel>, LlmError> {
        let entry = self
            .endpoints
            .get(endpoint)
            .ok_or_else(|| LlmError::invalid_request(format!("unknown endpoint `{endpoint}`")))?;
        entry
            .batch
            .as_ref()
            .ok_or_else(|| LlmError::unsupported("batch_inference", endpoint.to_string(), ""))
    }

    fn lifecycle(&self, endpoint: &str) -> Result<&Arc<dyn ModelLifecycle>, LlmError> {
        let entry = self
            .endpoints
            .get(endpoint)
            .ok_or_else(|| LlmError::invalid_request(format!("unknown endpoint `{endpoint}`")))?;
        entry
            .lifecycle
            .as_ref()
            .ok_or_else(|| LlmError::unsupported("model_lifecycle", endpoint.to_string(), ""))
    }
}

impl ChatModel for Client {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.endpoints.iter().find_map(|(id, e)| {
            let caps = e.chat.as_ref().and_then(|c| c.capabilities(model))?;
            Some(self.with_observed_window(id, model, caps))
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move { Client::chat(self, ctx, req).await })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move { Client::chat_stream(self, ctx, req).await })
    }
}

/// Builds a [`Client`]: endpoints, interceptors, routing and policy settings.
///
/// Every `with_*` method that registers an endpoint takes the endpoint id as its first
/// argument and replaces an earlier endpoint with the same id. Those that return `Result` fail
/// with [`LlmError::InvalidRequest`] when the shared HTTP transport cannot be built from the
/// transport config (an invalid proxy URL, PEM or default header) and, where a method builds
/// the signer itself, when the base URL has no scheme and host or uses plain `http://` for a
/// non-loopback host; other errors are listed on the method. The base URL is not contacted and
/// the signer's host policy is not checked against it until the first request, which fails if
/// the policy does not allow the host.
pub struct ClientBuilder {
    cache_policy: crate::CachePolicy,
    affinity: bool,
    attempt_sink: Option<AttemptSink>,
    duplicate_id: Option<String>,
    transport_config: TransportConfig,
    /// Built from `transport_config` on first use and shared by every endpoint registered
    /// after that, so they share one connection pool.
    transport: Option<HttpTransport>,
    endpoints: BTreeMap<String, EndpointEntry>,
    interceptors: Vec<Arc<dyn Interceptor>>,
    pii_policy: PiiPolicy,
    local_thresholds: LocalRoutingThresholds,
    catalog: Option<Arc<Catalog>>,
    learn_windows: bool,
    ewma: Option<Arc<EwmaTracker>>,
    discovery_ttl: Duration,
    defaults: bool,
    cancellation: bool,
    retry_enabled: bool,
    budget: Option<Arc<BudgetGuardInterceptor>>,
    concurrency: Option<Arc<ConcurrencyLimitInterceptor>>,
    #[cfg(feature = "vcr")]
    vcr: Option<Arc<VcrInterceptor>>,
    retry: Option<Arc<RetryInterceptor>>,
}

/// How long smart routing reuses an endpoint's model listing before asking it again.
pub const DEFAULT_DISCOVERY_TTL: Duration = Duration::from_secs(10);

impl Default for ClientBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ClientBuilder {
    /// An empty builder: no endpoints, the default transport config, [`PiiPolicy::Disabled`],
    /// default local thresholds and discovery TTL, the built-in catalog, an in-memory EWMA
    /// tracker, and the default interceptors (cancellation, an uncapped budget guard and
    /// retries with [`RetryPolicy::default`](crate::interceptor::RetryPolicy)).
    pub fn new() -> Self {
        Self {
            cache_policy: Default::default(),
            affinity: true,
            attempt_sink: None,
            transport_config: TransportConfig::default(),
            transport: None,
            endpoints: BTreeMap::new(),
            duplicate_id: None,
            interceptors: Vec::new(),
            pii_policy: PiiPolicy::Disabled,
            local_thresholds: LocalRoutingThresholds::default(),
            catalog: None,
            learn_windows: true,
            ewma: None,
            discovery_ttl: DEFAULT_DISCOVERY_TTL,
            defaults: true,
            cancellation: false,
            retry_enabled: true,
            budget: None,
            concurrency: None,
            #[cfg(feature = "vcr")]
            vcr: None,
            retry: None,
        }
    }

    /// Require approval for each chat dispatch and send receipts even on stream drop.
    /// With this option the budget guard reserves per attempt inside retry and routing.
    pub fn with_attempt_sink(mut self, sink: AttemptSink) -> Self {
        self.attempt_sink = Some(sink);
        self
    }

    /// How long smart routing caches each endpoint's model listing (served models and local
    /// instances). Defaults to [`DEFAULT_DISCOVERY_TTL`]. A listing is dropped early when the
    /// endpoint reports the model missing or its local resources exhausted.
    pub fn with_discovery_ttl(mut self, ttl: Duration) -> Self {
        self.discovery_ttl = ttl;
        self
    }

    /// Whether the client records the context window from a [`LlmError::ContextOverflow`]
    /// that reports one, see [`Client::observe_context_window`]. On by default.
    pub fn with_context_window_learning(mut self, on: bool) -> Self {
        self.learn_windows = on;
        self
    }

    /// Configure automatic prompt hints without changing caller-supplied hints.
    pub fn with_cache_policy(mut self, policy: crate::CachePolicy) -> Self {
        self.cache_policy = policy;
        self
    }

    /// Use stable prefix affinity among equally ready replicas of the same model.
    pub fn with_cache_affinity(mut self, enabled: bool) -> Self {
        self.affinity = enabled;
        self
    }

    /// Declare support for generated prompt hints on one deployment.
    pub fn set_prompt_cache(
        mut self,
        id: &str,
        mode: crate::PromptCache,
    ) -> Result<Self, LlmError> {
        self.endpoints
            .get_mut(id)
            .ok_or_else(|| LlmError::invalid_request("unknown prompt cache endpoint"))?
            .prompt_cache = mode;
        Ok(self)
    }

    /// Uses `catalog` for routing, pricing and capability lookups instead of
    /// [`Catalog::builtin`].
    pub fn with_catalog(mut self, catalog: Arc<Catalog>) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Add new model IDs, capabilities and rates without replacing existing prices.
    /// An explicit inventory limits this endpoint to those models for chat routing.
    pub fn with_endpoint_models(
        mut self,
        id: &str,
        models: impl IntoIterator<Item = CatalogModelEntry>,
    ) -> Result<Self, LlmError> {
        let ep = self
            .endpoints
            .get_mut(id)
            .ok_or_else(|| LlmError::invalid_request("unknown model endpoint"))?;
        let catalog = self
            .catalog
            .take()
            .unwrap_or_else(|| Arc::new(Catalog::builtin()));
        let mut snapshot = catalog.to_snapshot(catalog.generated_at());
        for model in models {
            if model.id.trim().is_empty()
                || !model.aliases.is_empty()
                || parse_virtual_route(&model.id).is_some()
                || catalog.resolve(&model.id).is_some()
                || snapshot.models.contains_key(&model.id)
            {
                return Err(LlmError::invalid_request(format!(
                    "endpoint `{id}` requires a new, unique model ID without aliases: `{}`",
                    model.id
                )));
            }
            ep.declared_models
                .insert(model.id.clone(), model.capabilities.clone());
            snapshot.models.insert(model.id.clone(), model);
        }
        self.catalog = Some(Arc::new(Catalog::from_snapshot(snapshot)));
        Ok(self)
    }

    /// Uses `ewma` to record and rank endpoint latency, for example a tracker loaded from disk
    /// or shared between clients, instead of a fresh in-memory one.
    pub fn with_ewma_tracker(mut self, ewma: Arc<EwmaTracker>) -> Self {
        self.ewma = Some(ewma);
        self
    }

    /// Settings for the HTTP transport that endpoints registered after this call share. It
    /// replaces a transport set with [`with_http_transport`](Self::with_http_transport).
    pub fn with_transport_config(mut self, config: TransportConfig) -> Self {
        self.transport_config = config;
        self.transport = None;
        self
    }

    /// Shares `transport` with every endpoint registered after this call, for example one
    /// wrapping the application's own client ([`HttpTransport::from_reqwest`]). Cloud metadata
    /// endpoints (IMDS, ECS, GCE) keep their own proxy-free transports.
    pub fn with_http_transport(mut self, transport: HttpTransport) -> Self {
        self.transport = Some(transport);
        self
    }

    /// The HTTP transport that endpoints registered next will share, built from the transport
    /// config on first use. Clones share one connection pool.
    pub fn http_transport(&mut self) -> Result<HttpTransport, LlmError> {
        if let Some(transport) = &self.transport {
            return Ok(transport.clone());
        }
        let transport = HttpTransport::new(self.transport_config.clone())?;
        self.transport = Some(transport.clone());
        Ok(transport)
    }

    /// Adds an interceptor. The built-in kinds take fixed places in the chain, whatever the
    /// order they are added in. Cancellation runs first, then custom interceptors in insertion
    /// order, then budget, concurrency, VCR, retry and routing. This lets the budget guard
    /// quote the request after custom transformations. Adding a built-in kind
    /// again replaces the earlier one. Built-in kinds are recognised by value, as `Arc<T>` and
    /// behind `Arc<dyn Interceptor>`; clones of a budget guard share its ledger.
    pub fn with_interceptor<I: Interceptor + 'static>(mut self, interceptor: I) -> Self {
        fn typed<T: Clone + 'static>(any: Option<&dyn std::any::Any>) -> Option<Arc<T>> {
            any?.downcast_ref::<T>().map(|t| Arc::new(t.clone()))
        }
        let any = interceptor.as_builtin();
        #[cfg(feature = "vcr")]
        if let Some(vcr) = typed::<VcrInterceptor>(any) {
            self.vcr = Some(vcr);
            return self;
        }
        if typed::<CancellationInterceptor>(any).is_some() {
            self.cancellation = true;
        } else if let Some(budget) = typed::<BudgetGuardInterceptor>(any) {
            self.budget = Some(budget);
        } else if let Some(limit) = typed::<ConcurrencyLimitInterceptor>(any) {
            self.concurrency = Some(limit);
        } else if let Some(retry) = typed::<RetryInterceptor>(any) {
            self.retry = Some(retry);
            self.retry_enabled = true;
        } else {
            self.interceptors.push(Arc::new(interceptor));
        }
        self
    }

    /// Leaves out the default cancellation, budget (uncapped, tracking spend and enforcing
    /// per-context caps) and retry stages. Interceptors added with
    /// [`with_interceptor`](Self::with_interceptor) are still installed.
    pub fn without_default_interceptors(mut self) -> Self {
        self.defaults = false;
        self
    }

    /// Leaves out retries, including the default retry stage and any added one.
    pub fn without_retry(mut self) -> Self {
        self.retry_enabled = false;
        self.retry = None;
        self
    }

    /// Scans every chat, embedding, rerank, token-count and batch request with
    /// [`PiiScanner`] before routing and applies `policy` when it finds something. Default
    /// [`PiiPolicy::Disabled`]. Pass-through requests are not scanned.
    pub fn with_pii_policy(mut self, policy: PiiPolicy) -> Self {
        self.pii_policy = policy;
        self
    }

    /// When a local endpoint counts as ready under [`SmartStrategy::LocalFirst`].
    pub fn with_local_routing_thresholds(mut self, thresholds: LocalRoutingThresholds) -> Self {
        self.local_thresholds = thresholds;
        self
    }

    /// Registers `entry` under its id, replacing any endpoint with the same id.
    pub fn register_endpoint(mut self, entry: EndpointEntry) -> Self {
        if self.endpoints.contains_key(&entry.id) {
            self.duplicate_id = Some(entry.id.clone());
        }
        self.endpoints.insert(entry.id.clone(), entry);
        self
    }

    /// Registers the endpoint that `plugin` builds for `id`, passing it the shared transport.
    ///
    /// # Errors
    ///
    /// Returns an error on transport or registration failure or a mismatched endpoint ID.
    pub fn with_plugin(
        mut self,
        id: impl Into<String>,
        plugin: &dyn ProviderPlugin,
    ) -> Result<Self, LlmError> {
        let transport = self.http_transport()?;
        let id = id.into();
        let entry = plugin.register(id.clone(), &transport)?;
        if entry.id != id {
            return Err(LlmError::invalid_request(format!(
                "plugin `{}` registered a different endpoint id than `{id}`",
                plugin.name()
            )));
        }
        if self.endpoints.contains_key(&entry.id) {
            self.duplicate_id = Some(entry.id.clone());
        }
        self.endpoints.insert(entry.id.clone(), entry);
        Ok(self)
    }

    /// Registers an OpenAI Responses API endpoint at `base_url` (for example
    /// `https://api.openai.com/v1`): chat and token counting go to `/responses`, embeddings
    /// and batch to Chat Completions at the same base URL, plus model listing and pass-through.
    /// `signer` must allow the base URL's host; for an API key prefer
    /// [`with_provider`](Self::with_provider), which builds a host-restricted bearer signer.
    #[cfg(feature = "openai")]
    pub fn with_openai_responses(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        self.responses_endpoint(id.into(), base_url.into(), signer, false)
    }

    #[cfg(feature = "openai")]
    fn responses_endpoint(
        mut self,
        id: String,
        base_url: String,
        signer: Arc<dyn AuthSigner>,
        xai: bool,
    ) -> Result<Self, LlmError> {
        let transport = self.http_transport()?;
        let compat = OpenAiChatAdapter::new(
            id.clone(),
            base_url.clone(),
            transport.clone(),
            signer.clone(),
        );
        let key_supported = base_url.trim_end_matches('/') == "https://api.openai.com/v1";
        let mut adapter = OpenResponsesAdapter::new(id.clone(), base_url, transport, signer);
        adapter.xai |= xai;
        let mut entry = EndpointEntry::open_responses(id, Arc::new(adapter), Arc::new(compat));
        if key_supported || xai {
            entry.prompt_cache = crate::PromptCache::Key;
        }
        Ok(self.register_endpoint(entry))
    }

    /// Registers an OpenAI Chat Completions endpoint at `base_url`: chat, embeddings, model
    /// listing, pass-through and (with the `batch` feature) batch. Output limits are sent as
    /// `max_completion_tokens`; for a server that reads only `max_tokens` use
    /// [`Provider::openai_compatible`] with [`with_provider`](Self::with_provider). `signer`
    /// must allow the base URL's host.
    #[cfg(feature = "openai")]
    pub fn with_openai_chat(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        self.openai_chat_endpoint(
            id.into(),
            base_url.into(),
            signer,
            MaxTokensField::default(),
            false,
        )
    }

    /// Registers an OpenAI Chat Completions endpoint. `max_tokens_field` picks the output-limit
    /// field: OpenAI's own API wants `max_completion_tokens`, while most compatible servers
    /// (local runtimes, DeepSeek, Together) only read `max_tokens`. `rerank` adds a
    /// `/rerank` endpoint at the same base URL.
    #[cfg(feature = "openai")]
    fn openai_chat_endpoint(
        mut self,
        id: String,
        base_url: String,
        signer: Arc<dyn AuthSigner>,
        max_tokens_field: MaxTokensField,
        rerank: bool,
    ) -> Result<Self, LlmError> {
        let transport = self.http_transport()?;
        let adapter = OpenAiChatAdapter::new(
            id.clone(),
            base_url.clone(),
            transport.clone(),
            signer.clone(),
        )
        .with_max_tokens_field(max_tokens_field);
        let mut entry = EndpointEntry::openai_chat(id.clone(), Arc::new(adapter));
        if base_url.trim_end_matches('/') == "https://api.openai.com/v1" {
            entry.prompt_cache = crate::PromptCache::Key;
        }
        if rerank {
            entry.rerank = Some(Arc::new(HttpRerankAdapter::new(
                id, base_url, transport, signer,
            )));
        }
        Ok(self.register_endpoint(entry))
    }

    /// Registers an Anthropic Messages API endpoint at `base_url` (for example
    /// `https://api.anthropic.com`): chat, token counting, model listing, pass-through and
    /// (with the `batch` feature) Message Batches. `signer` must allow the base URL's host and
    /// normally sends `x-api-key`.
    #[cfg(feature = "anthropic")]
    pub fn with_anthropic(
        mut self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let adapter = AnthropicAdapter::new(id.clone(), base_url, self.http_transport()?, signer);
        Ok(self.register_endpoint(EndpointEntry::anthropic(id, Arc::new(adapter))))
    }

    /// Registers a Google Gemini API (AI Studio) endpoint at `base_url` (for example
    /// `https://generativelanguage.googleapis.com/v1beta`): chat, embeddings, token counting,
    /// model listing, pass-through and (with the `batch` feature) batch. `signer` must allow the
    /// base URL's host and normally sends `x-goog-api-key`.
    #[cfg(feature = "gemini")]
    pub fn with_gemini(
        mut self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let adapter = GeminiAdapter::new(id.clone(), base_url, self.http_transport()?, signer);
        Ok(self.register_endpoint(EndpointEntry::gemini(id, Arc::new(adapter))))
    }

    /// Registers a Google Gemini Interactions API endpoint at `base_url` (for example
    /// `https://generativelanguage.googleapis.com/v1`): chat and background interactions
    /// through `/interactions`, model listing and pass-through. Embeddings, token counting and batch stay on
    /// [`with_gemini`](Self::with_gemini), which the Interactions API does not replace.
    /// `signer` must allow the base URL's host and normally sends `x-goog-api-key`.
    ///
    /// Interactions are not stored unless a request sets [`ChatRequest::store`] or continues a
    /// stored interaction with [`ChatRequest::previous_response_id`]; see
    /// [`GeminiInteractionsAdapter`](crate::protocols::GeminiInteractionsAdapter).
    #[cfg(feature = "gemini-interactions")]
    pub fn with_gemini_interactions(
        mut self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let (id, base_url) = (id.into(), base_url.into());
        let transport = self.http_transport()?;
        let models = GeminiAdapter::new(
            id.clone(),
            base_url.clone(),
            transport.clone(),
            signer.clone(),
        );
        let adapter = GeminiInteractionsAdapter::new(id.clone(), base_url, transport, signer);
        Ok(self.register_endpoint(EndpointEntry::gemini_interactions(
            id,
            Arc::new(adapter),
            Arc::new(models),
        )))
    }

    /// Registers a hosted provider with its API key, for example
    /// `with_provider("groq", Provider::GROQ, key)`, or the same API elsewhere with
    /// [`Provider::at`] and [`Provider::openai_compatible`]. The key is only sent to the base
    /// URL's host ([`TrustedHostPolicy::for_base_url`]).
    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    pub fn with_provider(
        self,
        id: impl Into<String>,
        provider: Provider,
        api_key: impl Into<SecretString>,
    ) -> Result<Self, LlmError> {
        let (id, base_url) = (id.into(), provider.base_url.into_owned());
        let policy = TrustedHostPolicy::for_base_url(&base_url)?;
        match provider.wire {
            #[cfg(feature = "openai")]
            ProviderWire::OpenAiResponses { xai } => {
                let signer = Arc::new(BearerAuthSigner::new(api_key, policy));
                self.responses_endpoint(id, base_url, signer, xai)
            }
            #[cfg(feature = "openai")]
            ProviderWire::OpenAiChat {
                max_tokens_field,
                rerank,
            } => {
                let signer = Arc::new(BearerAuthSigner::new(api_key, policy));
                self.openai_chat_endpoint(id, base_url, signer, max_tokens_field, rerank)
            }
            #[cfg(feature = "anthropic")]
            ProviderWire::AnthropicMessages => {
                let signer = Arc::new(HeaderAuthSigner::new("x-api-key", api_key, policy)?);
                self.with_anthropic(id, base_url, signer)
            }
            #[cfg(feature = "gemini")]
            ProviderWire::GeminiGenerate => {
                let signer = Arc::new(HeaderAuthSigner::new("x-goog-api-key", api_key, policy)?);
                self.with_gemini(id, base_url, signer)
            }
            #[cfg(feature = "gemini-interactions")]
            ProviderWire::GeminiInteractions => {
                let signer = Arc::new(HeaderAuthSigner::new("x-goog-api-key", api_key, policy)?);
                self.with_gemini_interactions(id, base_url, signer)
            }
        }
    }

    /// Registers AWS Bedrock in `region` at its default hosts (`bedrock-runtime`, `bedrock`
    /// and `bedrock-agent-runtime` under `{region}.amazonaws.com`): Converse chat,
    /// embeddings, rerank, token counting, model listing, pass-through and (with the `batch`
    /// feature) batch inference. The endpoint is marked ZDR. `signer` (SigV4 or a Bedrock API
    /// key) must allow all three hosts. `role_arn` is the IAM service role Bedrock assumes for
    /// batch jobs, and `stager` uploads batch input to S3.
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock(
        self,
        id: impl Into<String>,
        region: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
        role_arn: Option<String>,
        stager: Option<Arc<dyn BlobStager>>,
    ) -> Result<Self, LlmError> {
        let region = region.into();
        let [runtime, control, agent_runtime] =
            BedrockConverseAdapter::default_hosts(&region).map(|host| format!("https://{host}"));
        self.with_bedrock_custom(
            id,
            region,
            runtime,
            control,
            agent_runtime,
            signer,
            role_arn,
            stager,
        )
    }

    /// Like [`with_bedrock`](Self::with_bedrock), with explicit runtime, control-plane and
    /// agent-runtime base URLs, for VPC endpoints, FIPS hosts or test servers. `signer` must
    /// allow all three hosts.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_custom(
        mut self,
        id: impl Into<String>,
        region: impl Into<String>,
        runtime_base_url: impl Into<String>,
        control_base_url: impl Into<String>,
        agent_runtime_base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
        role_arn: Option<String>,
        stager: Option<Arc<dyn BlobStager>>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let adapter = self.bedrock_converse(
            &id,
            region.into(),
            runtime_base_url.into(),
            control_base_url.into(),
            agent_runtime_base_url.into(),
            signer,
            role_arn,
            stager,
        )?;
        Ok(self.register_endpoint(EndpointEntry::bedrock(id, Arc::new(adapter))))
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "bedrock")]
    fn bedrock_converse(
        &mut self,
        id: &str,
        region: String,
        runtime_base_url: String,
        control_base_url: String,
        agent_runtime_base_url: String,
        signer: Arc<dyn AuthSigner>,
        role_arn: Option<String>,
        stager: Option<Arc<dyn BlobStager>>,
    ) -> Result<BedrockConverseAdapter, LlmError> {
        let mut adapter = BedrockConverseAdapter::new(id, region, self.http_transport()?, signer)
            .with_base_urls(runtime_base_url, control_base_url)
            .with_agent_runtime_base_url(agent_runtime_base_url);
        if let Some(arn) = role_arn {
            adapter = adapter.with_role_arn(arn);
        }
        if let Some(s) = stager {
            adapter = adapter.with_blob_stager(s);
        }
        Ok(adapter)
    }

    /// Registers Bedrock with the API key in `AWS_BEARER_TOKEN_BEDROCK` when it is set, and
    /// otherwise with SigV4 and the default AWS credential chain.
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_default(
        mut self,
        id: impl Into<String>,
        region: impl Into<String>,
    ) -> Result<Self, LlmError> {
        let region = region.into();
        let signer = self.bedrock_default_signer(&region)?;
        self.with_bedrock(id, region, signer, None, None)
    }

    #[cfg(feature = "bedrock")]
    fn bedrock_default_signer(&mut self, region: &str) -> Result<Arc<dyn AuthSigner>, LlmError> {
        if let Some(api_key) = BedrockConverseAdapter::api_key_from_env() {
            return Ok(Self::bedrock_api_key_signer(region, api_key));
        }
        let creds = DefaultAwsCredentials::new()
            .with_region(region)
            .with_transport(self.http_transport()?);
        Ok(Arc::new(AwsSigV4Signer::bedrock(
            region.to_string(),
            Arc::new(creds),
        )))
    }

    #[cfg(feature = "bedrock")]
    fn bedrock_api_key_signer(
        region: &str,
        api_key: impl Into<SecretString>,
    ) -> Arc<dyn AuthSigner> {
        let policy = TrustedHostPolicy::https_hosts(BedrockConverseAdapter::default_hosts(region));
        Arc::new(BearerAuthSigner::new(api_key, policy))
    }

    /// Registers Bedrock in `region` with a Bedrock API key, sent as a bearer token only to the
    /// region's three default Bedrock hosts.
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_api_key(
        self,
        id: impl Into<String>,
        region: impl Into<String>,
        api_key: impl Into<SecretString>,
    ) -> Result<Self, LlmError> {
        let region = region.into();
        let signer = Self::bedrock_api_key_signer(&region, api_key);
        self.with_bedrock(id, region, signer, None, None)
    }

    /// Registers AWS Bedrock like [`with_bedrock`](Self::with_bedrock), with Claude chat sent
    /// through InvokeModel (`BedrockInvokeAdapter`) instead of Converse. Choose it for Claude
    /// models when a conversation needs system messages in the middle, tool changes or
    /// `thinking.block_binding`, which Converse cannot carry. Embeddings, rerank, token
    /// counting, discovery, batch and pass-through are the same as on a Converse endpoint, and
    /// its protocol is [`WireProtocol::BedrockInvoke`]. Models that are not Claude need a
    /// Converse endpoint.
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_invoke(
        self,
        id: impl Into<String>,
        region: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
        role_arn: Option<String>,
        stager: Option<Arc<dyn BlobStager>>,
    ) -> Result<Self, LlmError> {
        let region = region.into();
        let [runtime, control, agent_runtime] =
            BedrockConverseAdapter::default_hosts(&region).map(|host| format!("https://{host}"));
        self.with_bedrock_invoke_custom(
            id,
            region,
            runtime,
            control,
            agent_runtime,
            signer,
            role_arn,
            stager,
        )
    }

    /// Like [`with_bedrock_invoke`](Self::with_bedrock_invoke), with explicit runtime,
    /// control-plane and agent-runtime base URLs. `signer` must allow all three hosts.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_invoke_custom(
        mut self,
        id: impl Into<String>,
        region: impl Into<String>,
        runtime_base_url: impl Into<String>,
        control_base_url: impl Into<String>,
        agent_runtime_base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
        role_arn: Option<String>,
        stager: Option<Arc<dyn BlobStager>>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let converse = self.bedrock_converse(
            &id,
            region.into(),
            runtime_base_url.into(),
            control_base_url.into(),
            agent_runtime_base_url.into(),
            signer,
            role_arn,
            stager,
        )?;
        let adapter = BedrockInvokeAdapter::new(Arc::new(converse));
        Ok(self.register_endpoint(EndpointEntry::bedrock_invoke(id, Arc::new(adapter))))
    }

    /// [`with_bedrock_invoke`](Self::with_bedrock_invoke) with the API key in
    /// `AWS_BEARER_TOKEN_BEDROCK` when it is set, and otherwise SigV4 with the default AWS
    /// credential chain.
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_invoke_default(
        mut self,
        id: impl Into<String>,
        region: impl Into<String>,
    ) -> Result<Self, LlmError> {
        let region = region.into();
        let signer = self.bedrock_default_signer(&region)?;
        self.with_bedrock_invoke(id, region, signer, None, None)
    }

    /// [`with_bedrock_invoke`](Self::with_bedrock_invoke) with a Bedrock API key, sent as a
    /// bearer token only to the region's three default Bedrock hosts.
    #[cfg(feature = "bedrock")]
    pub fn with_bedrock_invoke_api_key(
        self,
        id: impl Into<String>,
        region: impl Into<String>,
        api_key: impl Into<SecretString>,
    ) -> Result<Self, LlmError> {
        let region = region.into();
        let signer = Self::bedrock_api_key_signer(&region, api_key);
        self.with_bedrock_invoke(id, region, signer, None, None)
    }

    /// Registers Google Vertex AI for `project` in `location` (a region such as
    /// `us-central1`, the `us` or `eu` multi-region, or `global`), at the host
    /// [`VertexAdapter::default_api_root`] gives for it. Serves chat, embeddings, token
    /// counting, model listing, pass-through and (with the `batch` feature) batch prediction;
    /// the endpoint is marked ZDR. `signer` must allow that host. `stager` uploads batch input to
    /// Cloud Storage.
    #[cfg(feature = "vertex")]
    pub fn with_vertex(
        mut self,
        id: impl Into<String>,
        project: impl Into<String>,
        location: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
        stager: Option<Arc<dyn BlobStager>>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let mut adapter = VertexAdapter::new(
            id.clone(),
            project,
            location,
            self.http_transport()?,
            signer,
        );
        if let Some(s) = stager {
            adapter = adapter.with_blob_stager(s);
        }
        Ok(self.register_endpoint(EndpointEntry::vertex(id, Arc::new(adapter))))
    }

    /// Registers Vertex AI with a bearer token from GCP Application Default Credentials, sent
    /// only to the location's Vertex host. Credentials are resolved on the first request, not
    /// here. Fails with [`LlmError::InvalidRequest`] when `location` is not a location id
    /// ([`VertexAdapter::is_valid_location`]), since it names the host the token is sent to.
    #[cfg(feature = "vertex")]
    pub fn with_vertex_adc(
        mut self,
        id: impl Into<String>,
        project: impl Into<String>,
        location: impl Into<String>,
    ) -> Result<Self, LlmError> {
        let location = location.into();
        if !VertexAdapter::is_valid_location(&location) {
            return Err(LlmError::invalid_request(format!(
                "invalid Vertex AI location `{location}`"
            )));
        }
        let policy = TrustedHostPolicy::for_base_url(&VertexAdapter::default_api_root(&location))?;
        let signer = GcpAdcTokenSource::new(self.http_transport()?).into_signer(policy);
        self.with_vertex(id, project, location, Arc::new(signer), None)
    }

    /// Registers an Ollama server at `base_url` (normally `http://localhost:11434`), marked
    /// local. Chat goes through its OpenAI-compatible `/v1` API; embeddings, model lifecycle,
    /// listing and pass-through use its native API. No credentials are sent, and only loopback
    /// hosts are allowed; use [`with_ollama_trusted`](Self::with_ollama_trusted) for another
    /// host. A private-network address such as `http://192.168.1.20:11434` is refused with an
    /// error that names the `TrustedHostPolicy` to pass there.
    #[cfg(feature = "local")]
    pub fn with_ollama(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, LlmError> {
        let base_url = base_url.into();
        loopback_runtime_url("with_ollama", &base_url)?;
        self.with_ollama_trusted(id, base_url, TrustedHostPolicy::localhost_only())
    }

    /// Registers an Ollama endpoint like [`with_ollama`](Self::with_ollama), allowing the
    /// hosts in `policy` (for example a LAN or Tailscale host) instead of loopback only.
    #[cfg(feature = "local")]
    pub fn with_ollama_trusted(
        mut self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        policy: TrustedHostPolicy,
    ) -> Result<Self, LlmError> {
        let (id, base_url) = (id.into(), base_url.into());
        let transport = self.http_transport()?;
        let signer: Arc<dyn AuthSigner> = Arc::new(NoAuthSigner::with_policy(policy));
        let chat = OllamaChat {
            endpoint_id: id.clone(),
            inner: local_openai_chat(&id, &base_url, &transport, &signer),
        };
        let local = TrustedHostPolicy::localhost_only()
            .validate_url(&base_url)
            .is_ok();
        let lifecycle = Arc::new(OllamaLifecycle::new(
            id.clone(),
            base_url,
            transport,
            signer,
        ));
        Ok(self.register_endpoint(
            EndpointEntry::local_runtime(id, WireProtocol::OllamaNative, local, lifecycle.clone())
                .with_chat(Arc::new(chat))
                .with_embeddings(lifecycle),
        ))
    }

    /// Registers an LM Studio server at `base_url` (normally `http://localhost:1234`), marked
    /// local, with no credentials and only loopback hosts allowed. See
    /// [`with_lmstudio_trusted`](Self::with_lmstudio_trusted) for how chat is routed.
    #[cfg(feature = "local")]
    pub fn with_lmstudio(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, LlmError> {
        let base_url = base_url.into();
        loopback_runtime_url("with_lmstudio", &base_url)?;
        self.with_lmstudio_trusted(id, base_url, TrustedHostPolicy::localhost_only())
    }

    /// Registers an LM Studio endpoint, allowing the hosts in `policy` (for example a LAN or
    /// Tailscale host) instead of loopback only.
    ///
    /// Chat requests with tools or a `ResponseFormat::JsonSchema` go to the OpenAI-compatible
    /// `/v1/chat/completions`; other chat goes to the native `/api/v1/chat`. Embeddings use
    /// `/v1`; lifecycle, model listing and pass-through use the native API.
    #[cfg(feature = "local")]
    pub fn with_lmstudio_trusted(
        mut self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        policy: TrustedHostPolicy,
    ) -> Result<Self, LlmError> {
        let (id, base_url) = (id.into(), base_url.into());
        let transport = self.http_transport()?;
        let signer: Arc<dyn AuthSigner> = Arc::new(NoAuthSigner::with_policy(policy));
        let compat = Arc::new(local_openai_chat(&id, &base_url, &transport, &signer));
        let local = TrustedHostPolicy::localhost_only()
            .validate_url(&base_url)
            .is_ok();
        let lifecycle = Arc::new(LmStudioLifecycle::new(
            id.clone(),
            base_url,
            transport,
            signer,
        ));
        let chat = Arc::new(LmStudioRoutingChat::new(
            id.clone(),
            lifecycle.clone(),
            compat.clone(),
        ));
        Ok(self.register_endpoint(
            EndpointEntry::local_runtime(id, WireProtocol::LmStudioNative, local, lifecycle)
                .with_chat(chat)
                .with_embeddings(compat),
        ))
    }

    /// Registers a llama.cpp server (`llama-server`) at `base_url`, marked local, with no
    /// credentials and only loopback hosts allowed. Chat, embeddings and rerank use its
    /// OpenAI-compatible `/v1` API; lifecycle, model listing, token counting and pass-through use
    /// its native API.
    #[cfg(feature = "local")]
    pub fn with_llamacpp(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, LlmError> {
        let base_url = base_url.into();
        loopback_runtime_url("with_llamacpp", &base_url)?;
        self.with_llamacpp_trusted(id, base_url, TrustedHostPolicy::localhost_only())
    }

    /// Registers a llama.cpp endpoint like [`with_llamacpp`](Self::with_llamacpp), allowing the
    /// hosts in `policy` (for example a LAN or Tailscale host) instead of loopback only.
    #[cfg(feature = "local")]
    pub fn with_llamacpp_trusted(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        policy: TrustedHostPolicy,
    ) -> Result<Self, LlmError> {
        let signer = Arc::new(NoAuthSigner::with_policy(policy));
        self.openai_v1_runtime(
            id.into(),
            base_url.into(),
            signer,
            WireProtocol::LlamaCppNative,
            LlamaCppLifecycle::new,
        )
    }

    /// Registers a vLLM server at `base_url`, marked local. Chat, embeddings and rerank use its
    /// OpenAI-compatible `/v1` API; lifecycle, model listing, token counting and pass-through use
    /// its native API. vLLM may require an API key, so the caller supplies `signer`, whose host
    /// policy must allow the base URL's host.
    #[cfg(feature = "local")]
    pub fn with_vllm(
        self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        self.openai_v1_runtime(
            id.into(),
            base_url.into(),
            signer,
            WireProtocol::VllmNative,
            VllmLifecycle::new,
        )
    }

    /// A local runtime that serves chat, embeddings and rerank on its OpenAI-compatible `/v1`
    /// surface, with lifecycle, discovery, token counting and pass-through on its native API.
    #[cfg(feature = "local")]
    fn openai_v1_runtime<L>(
        mut self,
        id: String,
        base_url: String,
        signer: Arc<dyn AuthSigner>,
        protocol: WireProtocol,
        lifecycle: impl FnOnce(String, String, HttpTransport, Arc<dyn AuthSigner>) -> L,
    ) -> Result<Self, LlmError>
    where
        L: ModelLifecycle + ModelDiscovery + TokenCountModel + RawTransport + 'static,
    {
        let transport = self.http_transport()?;
        let chat = Arc::new(local_openai_chat(&id, &base_url, &transport, &signer));
        let rerank = HttpRerankAdapter::new(
            id.clone(),
            openai_v1_url(&base_url),
            transport.clone(),
            signer.clone(),
        );
        let local = TrustedHostPolicy::localhost_only()
            .validate_url(&base_url)
            .is_ok();
        let lifecycle = Arc::new(lifecycle(id.clone(), base_url, transport, signer));
        Ok(self.register_endpoint(
            EndpointEntry::local_runtime(id, protocol, local, lifecycle.clone())
                .with_chat(chat.clone())
                .with_embeddings(chat)
                .with_rerank(Arc::new(rerank))
                .with_token_count(lifecycle),
        ))
    }

    /// Registers an Azure OpenAI resource through the v1 API, the current Azure OpenAI surface
    /// and the one to use for new code: chat and token counting go to the Responses API at
    /// `{resource_base_url}/openai/v1/responses`, embeddings and batch to the OpenAI-shaped
    /// endpoints under the same base URL, plus model listing and pass-through. No
    /// `api-version` is sent.
    ///
    /// `resource_base_url` is the resource endpoint, `https://{resource}.openai.azure.com` or
    /// `https://{resource}.services.ai.azure.com`. Each request's `model` names the deployment;
    /// `deployment` pins every request to one deployment instead, whatever the logical model
    /// id. For Foundry models served only through Chat Completions use
    /// [`with_azure_openai_v1_chat`](Self::with_azure_openai_v1_chat).
    ///
    /// `signer` must allow the resource host. It sends an `api-key` header (see
    /// [`with_azure_openai_v1_api_key`](Self::with_azure_openai_v1_api_key)) or an Entra ID
    /// bearer token for the scope `https://ai.azure.com/.default`.
    #[cfg(feature = "openai")]
    pub fn with_azure_openai_v1(
        mut self,
        id: impl Into<String>,
        resource_base_url: impl Into<String>,
        deployment: Option<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let (id, resource) = (id.into(), resource_base_url.into());
        let transport = self.http_transport()?;
        let mut compat =
            OpenAiChatAdapter::azure_v1(id.clone(), &resource, transport.clone(), signer.clone());
        let mut adapter = OpenResponsesAdapter::azure_v1(id.clone(), &resource, transport, signer);
        if let Some(deployment) = deployment {
            compat = compat.with_deployment(deployment.clone());
            adapter = adapter.with_deployment(deployment);
        }
        Ok(self.register_endpoint(EndpointEntry::open_responses(
            id,
            Arc::new(adapter),
            Arc::new(compat),
        )))
    }

    /// Registers an Azure OpenAI resource through the v1 API like
    /// [`with_azure_openai_v1`](Self::with_azure_openai_v1), with chat on Chat Completions
    /// (`{resource_base_url}/openai/v1/chat/completions`), for deployments that do not serve the
    /// Responses API. Serves chat, embeddings, model listing, pass-through and (with the
    /// `batch` feature) batch.
    #[cfg(feature = "openai")]
    pub fn with_azure_openai_v1_chat(
        mut self,
        id: impl Into<String>,
        resource_base_url: impl Into<String>,
        deployment: Option<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let (id, resource) = (id.into(), resource_base_url.into());
        let mut adapter =
            OpenAiChatAdapter::azure_v1(id.clone(), &resource, self.http_transport()?, signer);
        if let Some(deployment) = deployment {
            adapter = adapter.with_deployment(deployment);
        }
        Ok(self.register_endpoint(EndpointEntry::openai_chat(id, Arc::new(adapter))))
    }

    /// Registers an Azure OpenAI resource through the v1 Responses API like
    /// [`with_azure_openai_v1`](Self::with_azure_openai_v1), sending `api_key` in the `api-key`
    /// header only to the resource's host.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] if `resource_base_url` has no scheme and host, or uses
    /// plain `http://` for a non-loopback host.
    #[cfg(feature = "openai")]
    pub fn with_azure_openai_v1_api_key(
        self,
        id: impl Into<String>,
        resource_base_url: impl Into<String>,
        deployment: Option<String>,
        api_key: impl Into<SecretString>,
    ) -> Result<Self, LlmError> {
        let resource_base_url = resource_base_url.into();
        let policy = TrustedHostPolicy::for_base_url(&resource_base_url)?;
        let signer = Arc::new(HeaderAuthSigner::new("api-key", api_key, policy)?);
        self.with_azure_openai_v1(id, resource_base_url, deployment, signer)
    }

    /// Registers an Azure OpenAI deployment through the legacy dated API and Chat Completions:
    /// requests go to
    /// `{resource_base_url}/openai/deployments/{deployment}/...?api-version={api_version}`
    /// (the latest GA version is `2024-10-21`). Prefer
    /// [`with_azure_openai_v1`](Self::with_azure_openai_v1) for new code.
    ///
    /// Serves chat, embeddings, model listing, pass-through and (with the `batch` feature)
    /// batch. `signer` must allow the resource host; it sends an `api-key` header or an Entra ID
    /// bearer token.
    #[cfg(feature = "openai")]
    pub fn with_azure_openai(
        mut self,
        id: impl Into<String>,
        resource_base_url: impl Into<String>,
        deployment: impl Into<String>,
        api_version: impl Into<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let adapter = OpenAiChatAdapter::azure(
            id.clone(),
            resource_base_url,
            deployment,
            api_version,
            self.http_transport()?,
            signer,
        );
        Ok(self.register_endpoint(EndpointEntry::openai_chat(id, Arc::new(adapter))))
    }

    /// Registers an Azure OpenAI deployment through the legacy dated API like
    /// [`with_azure_openai`](Self::with_azure_openai), sending `api_key` in the `api-key` header
    /// only to the resource's host. Prefer
    /// [`with_azure_openai_v1_api_key`](Self::with_azure_openai_v1_api_key) for new code.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] if `resource_base_url` has no scheme and host, or uses
    /// plain `http://` for a non-loopback host.
    #[cfg(feature = "openai")]
    pub fn with_azure_openai_api_key(
        self,
        id: impl Into<String>,
        resource_base_url: impl Into<String>,
        deployment: impl Into<String>,
        api_version: impl Into<String>,
        api_key: impl Into<SecretString>,
    ) -> Result<Self, LlmError> {
        let resource_base_url = resource_base_url.into();
        let policy = TrustedHostPolicy::for_base_url(&resource_base_url)?;
        let signer = Arc::new(HeaderAuthSigner::new("api-key", api_key, policy)?);
        self.with_azure_openai(id, resource_base_url, deployment, api_version, signer)
    }

    /// Registers a rerank-only endpoint for a Cohere-style `/rerank` API (Cohere, Jina, Voyage,
    /// vLLM, Hugging Face TEI) at `base_url`, posting to `rerank_path` when given and `/rerank`
    /// otherwise. Pass-through is also served. `signer` must allow the base URL's host.
    pub fn with_rerank(
        mut self,
        id: impl Into<String>,
        base_url: impl Into<String>,
        rerank_path: Option<String>,
        signer: Arc<dyn AuthSigner>,
    ) -> Result<Self, LlmError> {
        let id = id.into();
        let mut adapter =
            HttpRerankAdapter::new(id.clone(), base_url, self.http_transport()?, signer);
        if let Some(path) = rerank_path {
            adapter = adapter.with_rerank_path(path);
        }
        let adapter = Arc::new(adapter);
        Ok(self.register_endpoint(
            EndpointEntry::new(id, WireProtocol::OpenAiChat)
                .with_rerank(adapter.clone())
                .with_raw(adapter),
        ))
    }

    /// Registers a model that runs in this process (for example a binding to an embedded
    /// inference library) as a local endpoint serving chat, lifecycle and model listing.
    pub fn with_in_process(
        self,
        id: impl Into<String>,
        backend: Arc<dyn InProcessBackend>,
    ) -> Self {
        let adapter = Arc::new(InProcessModelAdapter::new(backend));
        self.register_endpoint(
            EndpointEntry::new(id, WireProtocol::LlamaCppNative)
                .with_chat(adapter.clone())
                .with_lifecycle(adapter.clone())
                .with_discovery(adapter)
                .with_local(true),
        )
    }

    /// Gives an already-registered endpoint batch support by running batch rows through its
    /// own chat model, at most `max_concurrency` at a time, with jobs and results stored under
    /// `spool_dir`. Meant for local endpoints, whose runtimes have no batch API.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] if `endpoint_id` is not registered and
    /// [`LlmError::UnsupportedCapability`] if it has no chat.
    #[cfg(feature = "batch")]
    pub fn with_local_batch_spool(
        mut self,
        endpoint_id: &str,
        spool_dir: impl Into<PathBuf>,
        max_concurrency: usize,
    ) -> Result<Self, LlmError> {
        let entry = self.endpoints.get_mut(endpoint_id).ok_or_else(|| {
            LlmError::invalid_request(format!(
                "cannot attach local batch spool to unknown endpoint `{endpoint_id}`"
            ))
        })?;
        let chat = entry.chat.clone().ok_or_else(|| {
            LlmError::unsupported("chat for local batch spool", endpoint_id.to_string(), "")
        })?;
        entry.batch = Some(Arc::new(LocalBatchSpool::new(
            endpoint_id,
            chat,
            spool_dir,
            max_concurrency,
        )));
        Ok(self)
    }

    /// Overrides the `zdr` and `local` policy flags of an already-registered endpoint. `None`
    /// keeps preset defaults. Explicit retention settings take precedence.
    pub fn set_endpoint_flags(
        mut self,
        endpoint_id: &str,
        zdr: Option<bool>,
        local: Option<bool>,
    ) -> Result<Self, LlmError> {
        let entry = self.endpoints.get_mut(endpoint_id).ok_or_else(|| {
            LlmError::invalid_request(format!(
                "cannot set flags on unknown endpoint `{endpoint_id}`"
            ))
        })?;
        entry.local = local.unwrap_or(entry.local);
        entry.zdr = zdr.unwrap_or(entry.zdr || entry.local);
        Ok(self)
    }

    /// Overrides billing for a registered endpoint.
    pub fn set_endpoint_billing(
        mut self,
        id: &str,
        billable: Option<bool>,
    ) -> Result<Self, LlmError> {
        let entry = self
            .endpoints
            .get_mut(id)
            .ok_or_else(|| LlmError::invalid_request("unknown billing endpoint"))?;
        if billable.is_some() {
            entry.billable = billable;
        }
        Ok(self)
    }

    /// Build with strict endpoint validation. Use this for configuration-driven startup.
    pub fn try_build(self) -> Result<Client, LlmError> {
        if self.duplicate_id.is_some()
            || self
                .endpoints
                .keys()
                .any(|s| s.trim().is_empty() || s.len() > 128 || s.chars().any(char::is_control))
        {
            return Err(LlmError::invalid_request(
                "invalid or duplicate endpoint ID",
            ));
        }
        Ok(self.build())
    }

    /// Builds the client. Custom middleware runs after cancellation and before pricing,
    /// concurrency, VCR and retry so that the guard sees the final request.
    pub fn build(self) -> Client {
        let endpoints = Arc::new(self.endpoints);
        let catalog = self.catalog.unwrap_or_else(|| Arc::new(Catalog::builtin()));
        let ewma = self
            .ewma
            .unwrap_or_else(|| Arc::new(EwmaTracker::default()));

        let windows = Arc::new(ObservedWindows::new(self.learn_windows));
        let router = Arc::new(EndpointRouter {
            declared_ids: endpoints
                .values()
                .flat_map(|ep| ep.declared_models.keys().cloned())
                .collect(),
            cache_policy: self.cache_policy,
            affinity: self.affinity,
            prefixes: Default::default(),
            endpoints: endpoints.clone(),
            pii_policy: self.pii_policy,
            local_thresholds: self.local_thresholds,
            catalog: catalog.clone(),
            windows: windows.clone(),
            ewma: ewma.clone(),
            discovery: Arc::new(DiscoveryCache::new(self.discovery_ttl)),
            fallback_price: self.budget.as_ref().and_then(|b| b.fallback()),
            cooldowns: Default::default(),
        });
        let budget = self.budget.or_else(|| {
            self.defaults
                .then(|| Arc::new(BudgetGuardInterceptor::new(None)))
        });
        let budget = budget.map(|budget| {
            let router = router.clone();
            Arc::new(
                budget.with_chat_pricer(Arc::new(move |ctx, req| chat_quote(&router, ctx, req))),
            )
        });
        let retry = if self.retry_enabled {
            self.retry
                .or_else(|| self.defaults.then(|| Arc::new(RetryInterceptor::default())))
        } else {
            None
        };
        let cancellation = self.defaults || self.cancellation;
        let mut chain: Vec<Arc<dyn Interceptor>> = Vec::new();
        if cancellation {
            chain.push(Arc::new(CancellationInterceptor));
        }
        chain.extend(self.interceptors);
        if let Some(budget) = &budget
            && self.attempt_sink.is_none()
        {
            chain.push(budget.clone());
        }
        if let Some(limit) = &self.concurrency {
            chain.push(limit.clone());
        }
        #[cfg(feature = "vcr")]
        if let Some(vcr) = self.vcr {
            chain.push(vcr);
        }
        if let Some(retry) = retry {
            chain.push(retry);
        }
        let guard = CallGuard {
            cancellation,
            budget,
            concurrency: self.concurrency,
        };
        Client {
            attempt_sink: self.attempt_sink,
            endpoints,
            interceptors: Arc::new(chain),
            router,
            catalog,
            windows,
            ewma,
            guard,
            background: Arc::default(),
        }
    }
}

/// `{base_url}/v1`, where local runtimes serve their OpenAI-compatible API.
#[cfg(feature = "local")]
fn openai_v1_url(base_url: &str) -> String {
    format!("{}/v1", base_url.trim_end_matches('/'))
}

/// A local runtime's OpenAI-compatible chat surface, which reads `max_tokens`.
#[cfg(feature = "local")]
fn local_openai_chat(
    id: &str,
    base_url: &str,
    transport: &HttpTransport,
    signer: &Arc<dyn AuthSigner>,
) -> OpenAiChatAdapter {
    OpenAiChatAdapter::new(
        id,
        openai_v1_url(base_url),
        transport.clone(),
        signer.clone(),
    )
    .with_max_tokens_field(MaxTokensField::MaxTokens)
}

/// Ollama chat through its OpenAI-compatible `/v1/chat/completions`, which does not support
/// `tool_choice` or log probabilities (<https://docs.ollama.com/api/openai-compatibility>).
/// A request that asks for either fails under `Strict`; otherwise the option is removed and
/// the response carries a warning, instead of the server ignoring it silently. Reasoning
/// effort goes through as `reasoning_effort`, which Ollama maps to each model's `think`
/// levels.
#[cfg(feature = "local")]
struct OllamaChat {
    endpoint_id: String,
    inner: OpenAiChatAdapter,
}

#[cfg(feature = "local")]
impl OllamaChat {
    /// Removes what the endpoint would ignore, returning the warnings to report.
    fn preflight(&self, ctx: &CallContext, req: &mut ChatRequest) -> Result<Vec<String>, LlmError> {
        let strict = matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict);
        let mut warnings = Vec::new();
        let unsupported = |what: &str, warnings: &mut Vec<String>| {
            if strict {
                return Err(LlmError::unsupported(
                    what,
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push(format!(
                "Ollama's OpenAI-compatible chat does not support {what}; omitted"
            ));
            Ok(())
        };
        if req
            .tool_choice
            .as_ref()
            .is_some_and(|c| !matches!(c, connectllm_core::ToolChoice::Auto))
        {
            unsupported("tool_choice", &mut warnings)?;
        }
        if req.logprobs.is_some() {
            unsupported("logprobs", &mut warnings)?;
        }
        req.tool_choice = None;
        req.logprobs = None;
        Ok(warnings)
    }
}

#[cfg(feature = "local")]
impl ChatModel for OllamaChat {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.inner.capabilities(model).map(|mut caps| {
            caps.logprobs = CapabilityLevel::Unsupported;
            caps
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let warnings = self.preflight(ctx, &mut req)?;
            let mut resp = self.inner.chat(ctx, req).await?;
            resp.meta.warnings.splice(0..0, warnings);
            Ok(resp)
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let warnings = self.preflight(ctx, &mut req)?;
            let stream = self.inner.chat_stream(ctx, req).await?;
            if warnings.is_empty() {
                return Ok(stream);
            }
            let stream = stream.map(move |mut item| {
                if let Ok(StreamEvent::MessageEnd { meta, .. }) = &mut item {
                    meta.warnings.splice(0..0, warnings.iter().cloned());
                }
                item
            });
            Ok(Box::pin(stream) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

/// How long the reasoning settings LM Studio lists for a model are kept before they are asked
/// for again, and how long an unanswered ask is not repeated.
#[cfg(feature = "local")]
const LMSTUDIO_LEVELS_TTL: Duration = Duration::from_secs(300);
#[cfg(feature = "local")]
const LMSTUDIO_LEVELS_RETRY: Duration = Duration::from_secs(30);

/// The reasoning settings a model lists, and when the entry stops being used.
#[cfg(feature = "local")]
type ListedLevels = (Instant, Arc<Vec<String>>);

#[cfg(feature = "local")]
struct LmStudioRoutingChat {
    endpoint_id: String,
    native: Arc<LmStudioLifecycle>,
    openai_compat: Arc<OpenAiChatAdapter>,
    levels: Mutex<HashMap<String, ListedLevels>>,
}

#[cfg(feature = "local")]
impl LmStudioRoutingChat {
    fn new(
        endpoint_id: String,
        native: Arc<LmStudioLifecycle>,
        openai_compat: Arc<OpenAiChatAdapter>,
    ) -> Self {
        Self {
            endpoint_id,
            native,
            openai_compat,
            levels: Mutex::default(),
        }
    }

    fn needs_openai_compat(req: &ChatRequest) -> bool {
        !req.tools.is_empty()
            || matches!(req.response_format, Some(ResponseFormat::JsonSchema { .. }))
    }

    /// The reasoning settings LM Studio lists for `model`, from `/api/v1/models`. Empty when it
    /// does not list any or cannot be asked; a failed ask is not repeated for a short while, and
    /// never fails the chat.
    async fn reasoning_levels(&self, ctx: &CallContext, model: &str) -> Arc<Vec<String>> {
        let cached = {
            let map = self.levels.lock().unwrap_or_else(|e| e.into_inner());
            map.get(model)
                .filter(|(until, _)| *until > Instant::now())
                .map(|(_, levels)| Arc::clone(levels))
        };
        if let Some(levels) = cached {
            return levels;
        }
        let listed = ModelLifecycle::list_models(&*self.native, ctx).await;
        let (ttl, levels) = match &listed {
            Ok(models) => (
                LMSTUDIO_LEVELS_TTL,
                models
                    .iter()
                    .find(|m| m.id == model)
                    .map(|m| m.reasoning_levels.clone())
                    .unwrap_or_default(),
            ),
            Err(_) => (LMSTUDIO_LEVELS_RETRY, Vec::new()),
        };
        let levels = Arc::new(levels);
        self.levels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                model.to_string(),
                (Instant::now() + ttl, Arc::clone(&levels)),
            );
        levels
    }

    /// Sends the reasoning setting the model lists that is nearest to the effort asked for.
    /// LM Studio models list their own settings (one has no `medium`, another only `on` and
    /// `off`); a setting outside the list makes LM Studio fall back to `on` and log a warning.
    /// Returns the warnings to report. A raw `reasoning` or `reasoning_effort` in
    /// `extra_params` is left alone.
    async fn fit_reasoning(
        &self,
        ctx: &CallContext,
        req: &mut ChatRequest,
    ) -> Result<Vec<String>, LlmError> {
        let Some(effort) = req.reasoning.as_ref().and_then(|r| r.effort) else {
            return Ok(Vec::new());
        };
        if req.extra_params.contains_key("reasoning")
            || req.extra_params.contains_key("reasoning_effort")
        {
            return Ok(Vec::new());
        }
        let levels = self.reasoning_levels(ctx, &req.model).await;
        let listed = || levels.join(", ");
        match crate::protocols::pick_lmstudio_reasoning(effort, &levels) {
            crate::protocols::ReasoningPick::Unchanged => Ok(Vec::new()),
            crate::protocols::ReasoningPick::Send { level, exact } => {
                let mut warnings = Vec::new();
                if !exact {
                    if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                        return Err(LlmError::unsupported(
                            format!("reasoning effort `{}`", effort.as_str()),
                            self.endpoint_id.clone(),
                            req.model.clone(),
                        ));
                    }
                    warnings.push(format!(
                        "LM Studio model `{}` has no `{}` reasoning setting (it lists {}); sent `{level}`",
                        req.model,
                        effort.as_str(),
                        listed(),
                    ));
                }
                // The native chat reads `reasoning`; the OpenAI-compatible chat reads
                // `reasoning_effort`. Either replaces what the adapter would have built.
                // The two endpoints do not spell "no reasoning" alike: the native one takes
                // `off`, as the model lists it, and the OpenAI-compatible one rejects that and
                // takes `none`.
                let (key, level) = if Self::needs_openai_compat(req) {
                    (
                        "reasoning_effort",
                        if level == "off" { "none" } else { level },
                    )
                } else {
                    ("reasoning", level)
                };
                req.extra_params
                    .insert(key.into(), serde_json::Value::String(level.into()));
                Ok(warnings)
            }
            crate::protocols::ReasoningPick::ModelDefault => {
                if let Some(reasoning) = req.reasoning.as_mut() {
                    reasoning.effort = None;
                }
                Ok(vec![format!(
                    "LM Studio model `{}` lists only {}, so reasoning effort `{}` was not sent and the model's own setting applies",
                    req.model,
                    listed(),
                    effort.as_str(),
                )])
            }
        }
    }
}

#[cfg(feature = "local")]
impl ChatModel for LmStudioRoutingChat {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.native
            .capabilities(model)
            .or_else(|| self.openai_compat.capabilities(model))
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let warnings = self.fit_reasoning(ctx, &mut req).await?;
            let mut resp = if Self::needs_openai_compat(&req) {
                self.openai_compat.chat(ctx, req).await?
            } else {
                self.native.chat(ctx, req).await?
            };
            resp.meta.warnings.splice(0..0, warnings);
            Ok(resp)
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let warnings = self.fit_reasoning(ctx, &mut req).await?;
            let stream = if Self::needs_openai_compat(&req) {
                self.openai_compat.chat_stream(ctx, req).await?
            } else {
                self.native.chat_stream(ctx, req).await?
            };
            if warnings.is_empty() {
                return Ok(stream);
            }
            let stream = stream.map(move |mut item| {
                if let Ok(StreamEvent::MessageEnd { meta, .. }) = &mut item {
                    meta.warnings.splice(0..0, warnings.iter().cloned());
                }
                item
            });
            Ok(Box::pin(stream) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}
