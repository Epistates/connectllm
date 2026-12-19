use crate::auth::{VirtualKeyConfig, is_sha256_hex};
use connectllm_core::ModelPricing;
use connectllm_engine::transport::TransportConfig;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Duration;

/// Prompt routing and gateway response cache controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheConfig {
    /// Generated provider hints.
    pub prompt: connectllm_engine::CachePolicy,
    /// Prefix-aware routing among equivalent replicas.
    pub affinity: Affinity,
    /// Exact response reuse, off by default.
    #[cfg(feature = "response-cache")]
    pub responses: ResponseCacheConfig,
}
/// Local ranking policy for repeated prefixes.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Affinity {
    /// Keep ordinary tie breaking.
    Off,
    /// Prefer the same replica for the same stable prefix.
    #[default]
    Auto,
}
/// When a request can reuse a response.
#[cfg(feature = "response-cache")]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Reuse {
    /// Never reuse responses.
    #[default]
    Off,
    /// Require x-connectllm-cache: allow.
    Request,
    /// Eligible requests on revisioned endpoints unless explicitly disabled.
    Auto,
}
/// Shared response storage on a single Redis or Valkey endpoint.
#[cfg(feature = "redis-cache")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedisCacheConfig {
    /// Environment variable containing a connection URL. Never put the URL here.
    pub url_env: String,
    /// Separate environments sharing the same database.
    pub namespace: String,
    /// Deadline per cache operation including the first connection.
    #[serde(default = "redis_timeout")]
    pub timeout_ms: u64,
}

#[cfg(feature = "redis-cache")]
fn redis_timeout() -> u64 {
    100
}

/// Bounded exact cache configuration.
#[cfg(feature = "response-cache")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResponseCacheConfig {
    /// Automatic reuse requires a revision per eligible deployment.
    pub mode: Reuse,
    /// Seconds from insertion, never refreshed on a read.
    pub ttl_seconds: u64,
    /// Budget for memory or SQLite payloads in MiB. Redis uses its server limit.
    pub max_memory_mb: usize,
    /// Operator-managed revision per endpoint. Bump to invalidate.
    pub revisions: BTreeMap<String, String>,
    /// Optional private, dedicated SQLite file. Stores plaintext outputs.
    pub sqlite_path: Option<String>,
    /// Use shared Redis storage instead of process memory or SQLite.
    #[cfg(feature = "redis-cache")]
    pub redis: Option<RedisCacheConfig>,
}
#[cfg(feature = "response-cache")]
impl Default for ResponseCacheConfig {
    fn default() -> Self {
        Self {
            mode: Reuse::Off,
            ttl_seconds: 60,
            max_memory_mb: 8,
            revisions: BTreeMap::new(),
            sqlite_path: None,
            #[cfg(feature = "redis-cache")]
            redis: None,
        }
    }
}
#[cfg(feature = "response-cache")]
impl ResponseCacheConfig {
    /// Reject ambiguous or unbounded policies.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=86400).contains(&self.ttl_seconds) || !(1..=1024).contains(&self.max_memory_mb) {
            return Err("cache requires ttl_seconds 1..86400 and max_memory_mb 1..1024".into());
        }
        if self.mode == Reuse::Auto && self.revisions.is_empty() {
            return Err("automatic reuse requires cache.responses.revisions".into());
        }
        if self.revisions.values().any(|v| v.trim().is_empty()) {
            return Err("empty cache revision".into());
        }
        #[cfg(feature = "redis-cache")]
        if let Some(r) = &self.redis {
            if self.sqlite_path.is_some() || self.mode == Reuse::Off || self.revisions.is_empty() {
                return Err("Redis requires enabled response caching, deployment revisions and no sqlite_path".into());
            }
            if r.namespace.is_empty()
                || r.namespace.len() > 64
                || !r
                    .namespace
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                || r.url_env.is_empty()
                || !r
                    .url_env
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || !(1..=5000).contains(&r.timeout_ms)
            {
                return Err("Redis requires a URL environment variable name, a 1..64 character alphanumeric namespace (also _ or -), and timeout_ms 1..5000".into());
            }
        }
        if let Some(path) = &self.sqlite_path
            && (path.trim().is_empty() || self.mode == Reuse::Off || self.revisions.is_empty())
        {
            return Err("persistent caching requires a dedicated file, enabled mode and deployment revisions".into());
        }
        Ok(())
    }
}

/// Per-model declaration for an operator-managed deployment.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDeclaration {
    /// Combined token window.
    pub context_window: u64,
    /// Maximum output tokens.
    pub max_output_tokens: u64,
    /// Native streaming.
    #[serde(default)]
    pub streaming: bool,
    /// Native tool calls.
    #[serde(default)]
    pub tools: bool,
    /// Native structured output.
    #[serde(default)]
    pub structured_output: bool,
    /// Provider prefix caching.
    #[serde(default)]
    pub prompt_caching: bool,
    /// Native embeddings.
    #[serde(default)]
    pub embeddings: bool,
    /// Operator pricing, microdollars per million tokens.
    pub pricing: Option<ModelPricing>,
}
impl ModelDeclaration {
    pub(crate) fn entry(
        &self,
        id: &str,
        endpoint: &str,
    ) -> Result<connectllm_engine::catalog::CatalogModelEntry, String> {
        use connectllm_core::{CapabilityLevel, ModelCapabilities};
        if self.context_window == 0
            || self.max_output_tokens == 0
            || self.max_output_tokens > self.context_window
        {
            return Err(format!(
                "model `{id}` requires 0 < max_output_tokens <= context_window"
            ));
        }
        let level = |yes| {
            if yes {
                CapabilityLevel::Native
            } else {
                CapabilityLevel::Unsupported
            }
        };
        let mut c = ModelCapabilities::default();
        c.context_window = self.context_window;
        c.max_output_tokens = self.max_output_tokens;
        c.streaming = level(self.streaming);
        c.tools = level(self.tools);
        c.json_schema = level(self.structured_output);
        c.prompt_caching = level(self.prompt_caching);
        c.embeddings = level(self.embeddings);
        let mut model = connectllm_engine::catalog::CatalogModelEntry::new(id, endpoint, c);
        model.pricing = self.pricing.clone();
        Ok(model)
    }
}

/// One upstream endpoint: a `[[endpoints]]` block of the gateway config.
///
/// [`ProviderRegistry::apply_endpoints`](crate::ProviderRegistry::apply_endpoints) hands each
/// block to the [`EndpointFactory`](crate::EndpointFactory) registered for its `protocol`. Most
/// fields apply only to some protocols. Validation rejects misplaced built-in options.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EndpointConfig {
    /// Endpoint id, used for routing (`x-connectllm-endpoint`, `default_endpoint`), key
    /// allowlists, metrics and the audit ledger.
    pub id: String,
    /// Factory name. The built-ins are `open_responses`, `openai_chat`, `anthropic_messages`,
    /// `gemini_generate`, `gemini_interactions`, `vllm_native`, `ollama_native`,
    /// `lmstudio_native`, `llamacpp_native`, `bedrock_converse`, `bedrock_invoke`,
    /// `azure_openai`, `rerank` and `vertex_generate`.
    pub protocol: String,
    /// Optional deployment inventory. Each logical ID must be unique in the catalog.
    #[serde(default)]
    pub models: BTreeMap<String, ModelDeclaration>,
    /// Override the deployment's automatic prompt hint capability.
    #[serde(default)]
    pub prompt_cache: Option<connectllm_engine::PromptCache>,
    /// Upstream base URL. Bedrock and Vertex derive it from the region or location when empty.
    #[serde(default)]
    pub base_url: String,
    /// Environment variable holding the upstream API key. Without it the endpoint sends no
    /// credentials (Bedrock and Vertex use their cloud credentials instead).
    #[serde(default)]
    pub auth_env: Option<String>,
    /// Header that carries the key from `auth_env` verbatim, such as `x-api-key`. Without it
    /// the key is sent as `Authorization: Bearer`.
    #[serde(default)]
    pub auth_header: Option<String>,
    /// Hosts the endpoint's signer may send credentials to, over HTTPS (plain HTTP only to
    /// loopback). Empty derives the policy from the base URL's host and port; local runtimes
    /// default to loopback only.
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    /// AWS region for `bedrock_converse` and `bedrock_invoke`. Defaults to the profile's or environment's region,
    /// then `us-east-1`.
    #[serde(default)]
    pub region: Option<String>,
    /// GCP project id. Required for `vertex_generate`.
    #[serde(default)]
    pub project: Option<String>,
    /// GCP location for `vertex_generate`, such as `us-central1` (the default) or `global`.
    #[serde(default)]
    pub location: Option<String>,
    /// IAM role ARN that Bedrock assumes to run batch jobs. Bedrock batch fails without it.
    #[serde(default)]
    pub role_arn: Option<String>,
    /// Azure OpenAI deployment name for `azure_openai`. Required with `api_version` (the legacy
    /// deployments API). On the v1 API it is optional and, when set, every request goes to
    /// this deployment whatever model it names; without it the request's model must be a
    /// deployment name.
    #[serde(default)]
    pub deployment: Option<String>,
    /// Azure OpenAI `api-version`, such as `2024-10-21` (the latest GA dated version). Setting
    /// it selects the legacy API at `{base_url}/openai/deployments/{deployment}`, with chat on
    /// Chat Completions. Without it the endpoint uses the v1 API at `{base_url}/openai/v1`,
    /// which takes no `api-version`.
    #[serde(default)]
    pub api_version: Option<String>,
    /// The API that serves chat on an `azure_openai` v1 endpoint: `responses` (the default) or
    /// `chat_completions`, for Foundry deployments without the Responses API. The legacy API
    /// (`api_version` set) only offers `chat_completions`.
    #[serde(default)]
    pub chat_api: Option<String>,
    /// Path joined to `base_url` for `rerank` endpoints. Defaults to `/rerank`.
    #[serde(default)]
    pub rerank_path: Option<String>,
    /// AWS shared-config profile used for Bedrock credentials and region.
    #[serde(default)]
    pub aws_profile: Option<String>,
    /// Lets the Bedrock credential chain query EC2 instance metadata (IMDSv2).
    #[serde(default)]
    pub aws_use_imds: bool,
    /// Lets the Bedrock credential chain run a profile's `credential_process` command.
    #[serde(default)]
    pub aws_allow_credential_process: bool,
    /// Lets Vertex fall back to the GCE metadata server for tokens when no other Application
    /// Default Credentials are found.
    #[serde(default)]
    pub gcp_use_metadata: bool,
    /// Bedrock control-plane base URL (model listing, batch jobs). Defaults to the regional
    /// `bedrock` host.
    #[serde(default)]
    pub control_base_url: Option<String>,
    /// Bedrock Agent Runtime base URL (rerank). Defaults to the regional `bedrock-agent-runtime`
    /// host.
    #[serde(default)]
    pub agent_runtime_base_url: Option<String>,
    /// Vertex Model Garden publishers whose models `/v1/models` lists. Empty lists only
    /// `google`.
    #[serde(default)]
    pub vertex_publishers: Vec<String>,
    /// Resume a dropped Gemini stream from its latest checkpoint, for `gemini_generate` and
    /// `vertex_generate`. Off by default, because it holds output back between checkpoints,
    /// about every 5,000 tokens, once a response is long. See
    /// `GeminiAdapter::with_stream_resume`.
    #[serde(default)]
    pub gemini_stream_resume: Option<bool>,
    /// Most continuation requests, resumes included, one Gemini call may make, for
    /// `gemini_generate` and `vertex_generate`. Defaults to 16; `0` turns continuation off. See
    /// `GeminiAdapter::with_max_continuations`.
    #[serde(default)]
    pub gemini_max_continuations: Option<u32>,
    /// Deployment retention assertion. Hosted endpoints default to false.
    #[serde(default)]
    pub zdr: Option<bool>,
    /// Trust this deployment as local. Runtime presets infer locality only for loopback.
    #[serde(default)]
    pub local: bool,
    /// Override billing independently of location. Defaults to charging remote calls.
    #[serde(default)]
    pub billable: Option<bool>,
    /// `gen_ai.provider.name` reported in telemetry for this endpoint. Defaults to the
    /// OpenTelemetry well-known value for the protocol and host (`azure.ai.openai`, `x_ai`,
    /// `deepseek`, `groq`, …), or `openai` for other OpenAI-compatible servers.
    #[serde(default)]
    pub otel_provider_name: Option<String>,
    /// Keys of the block that no other field claims, for custom factories. The built-in
    /// factories reject them during configuration validation.
    #[serde(flatten, default)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl EndpointConfig {
    pub(crate) fn validate_builtin(&self) -> Result<(), String> {
        if !self.extra.is_empty() {
            return Err(format!("unknown options for endpoint `{}`", self.id));
        }
        let aws = self.region.is_some()
            || self.role_arn.is_some()
            || self.aws_profile.is_some()
            || self.aws_use_imds
            || self.aws_allow_credential_process
            || self.control_base_url.is_some()
            || self.agent_runtime_base_url.is_some();
        let vertex = self.project.is_some()
            || self.location.is_some()
            || self.gcp_use_metadata
            || !self.vertex_publishers.is_empty();
        let azure =
            self.deployment.is_some() || self.api_version.is_some() || self.chat_api.is_some();
        for (configured, expected) in [
            (aws, "bedrock_converse"),
            (vertex, "vertex_generate"),
            (azure, "azure_openai"),
            (self.rerank_path.is_some(), "rerank"),
        ] {
            // `bedrock_invoke` is Bedrock with Claude chat sent through InvokeModel.
            let is_expected = self.protocol == expected
                || (expected == "bedrock_converse" && self.protocol == "bedrock_invoke");
            if configured && !is_expected {
                return Err(format!(
                    "endpoint `{}` has options specific to `{expected}`",
                    self.id
                ));
            }
        }
        if (self.gemini_stream_resume.is_some() || self.gemini_max_continuations.is_some())
            && !matches!(
                self.protocol.as_str(),
                "gemini_generate" | "vertex_generate"
            )
        {
            return Err(format!(
                "endpoint `{}` has Gemini continuation options, which only `gemini_generate` and `vertex_generate` take",
                self.id
            ));
        }
        if self.auth_header.is_some() && self.auth_env.is_none() {
            return Err(format!(
                "endpoint `{}` needs auth_env for auth_header",
                self.id
            ));
        }
        if self.auth_env.is_some()
            && matches!(
                self.protocol.as_str(),
                "vertex_generate" | "lmstudio_native" | "ollama_native" | "llamacpp_native"
            )
        {
            return Err(format!("endpoint `{}` does not support auth_env", self.id));
        }
        Ok(())
    }
}

/// The gateway's TOML configuration file, as read by `connectllm serve --config`.
///
/// Every field has a default, so an empty file is a valid loopback-only config. Call
/// [`validate`](Self::validate) after deserializing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct GatewayConfig {
    /// Optional cache controls.
    #[serde(default)]
    pub cache: CacheConfig,
    /// Listen address. Defaults to `127.0.0.1:8080`. A non-loopback address requires at least
    /// one virtual key.
    #[serde(default = "default_bind")]
    pub bind: String,
    /// SQLite audit ledger file. Defaults to `.connectllm/ledger.db`.
    #[serde(default = "default_ledger")]
    pub ledger_path: String,
    /// File holding the hex HMAC key for the ledger chain. `CONNECTLLM_LEDGER_KEY` takes
    /// precedence; without either, a key file is generated next to the ledger.
    #[serde(default)]
    pub ledger_key_path: Option<String>,
    /// What to do when a request contains PII: `disabled`, `pin_to_local_only`,
    /// `pin_to_local_or_zdr` (the default) or `block`. `connectllm serve` treats any other value
    /// as `pin_to_local_or_zdr`.
    #[serde(default = "default_pii")]
    pub pii_policy: String,
    /// Requires a virtual key even when none are configured; then only `/healthz`, and
    /// `/metrics` with the metrics token, answer. Authentication is always required when keys
    /// exist.
    #[serde(default)]
    pub require_auth: bool,
    /// Forwards the raw request body unchanged when the route resolves to a single endpoint
    /// whose protocol matches the request's dialect and no virtual route rewrote the model.
    /// Defaults to `true`.
    #[serde(default = "default_true")]
    pub enable_passthrough: bool,
    /// Reject chat requests that cannot be relayed in their native dialect.
    #[serde(default)]
    pub require_native_chat: bool,
    /// Allow per-key exact response reuse for explicitly opted-in, pinned text requests.
    #[cfg(feature = "response-cache")]
    #[serde(default)]
    pub enable_response_cache: bool,

    /// Largest accepted request body, in bytes. Defaults to 8 MiB.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    /// Time allowed to receive the whole request body, after the headers.
    #[serde(default = "default_body_read_timeout_secs")]
    pub body_read_timeout_secs: u64,
    /// Time allowed to receive the request line and headers (HTTP/1.1), including the idle time
    /// between keep-alive requests.
    #[serde(default = "default_header_read_timeout_secs")]
    pub header_read_timeout_secs: u64,
    /// Time allowed from the request headers to the response headers. For streaming responses
    /// this covers setup until the first upstream byte, not the whole stream.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    /// Requests served at once, streams included; more get 503 with `Retry-After`.
    #[serde(default = "default_max_concurrent_requests")]
    pub max_concurrent_requests: usize,
    /// Time a response write may wait on a client that is not reading. The connection is then
    /// closed, a stream is settled as abandoned by the client (499), and its concurrency permit
    /// is released. Defaults to 120.
    #[serde(default = "default_response_write_timeout_secs")]
    pub response_write_timeout_secs: u64,
    /// Time in-flight requests get to finish after shutdown starts. Requests still running
    /// then are cancelled and settled in the ledger before the process exits. Defaults to
    /// `request_timeout_secs`.
    #[serde(default)]
    pub shutdown_drain_secs: Option<u64>,
    /// Open client connections; further connections wait in the listen backlog.
    #[serde(default = "default_max_connections")]
    pub max_connections: usize,
    /// SHA-256 of a bearer token that may read `/metrics` (in addition to admin keys).
    #[serde(default)]
    pub metrics_token_sha256: Option<String>,
    /// Minimum seconds between upstream model listings triggered by `/v1/models?live=true`.
    #[serde(default = "default_live_models_min_interval_secs")]
    pub live_models_min_interval_secs: u64,
    /// Price used for models missing from the catalog. Without it, keys with a budget cannot
    /// call unpriced remote models.
    #[serde(default)]
    pub fallback_pricing: Option<ModelPricing>,
    /// `anthropic-beta` values the operator accepts the cost risk of. Pass-through forwards the
    /// header exactly as the client sent it, except that the code execution (`code-execution-*`)
    /// and skills (`skills-*`) betas are billed by container time, which the ledger cannot see,
    /// so a request naming one is refused with a 400 unless that exact value is listed here.
    /// Fast mode and the other betas are priced and always forwarded.
    #[serde(default)]
    pub anthropic_beta_allowlist: Vec<String>,
    /// HTTP(S) proxy for all upstream calls.
    #[serde(default)]
    pub upstream_proxy_url: Option<String>,
    /// PEM file with extra root certificates for upstream TLS.
    #[serde(default)]
    pub upstream_ca_path: Option<String>,
    /// Seconds allowed to open an upstream connection. Defaults to 10.
    #[serde(default = "default_upstream_connect_timeout_secs")]
    pub upstream_connect_timeout_secs: u64,
    /// Seconds allowed for a whole upstream request. Defaults to 120.
    #[serde(default = "default_upstream_timeout_secs")]
    pub upstream_timeout_secs: u64,
    /// Endpoint id that requests without an `x-connectllm-endpoint` header are pinned to.
    /// Without it, requests go to the first suitable endpoint in local-first order and fall
    /// back through the rest.
    #[serde(default)]
    pub default_endpoint: Option<String>,
    /// Signed model catalog used for pricing and routing: a JSON envelope written by
    /// `connectllm catalog sign` or `connectllm catalog import-models-dev --key`. Requires
    /// `catalog_pubkey_path`; without it the built-in catalog is used.
    #[serde(default)]
    pub catalog_path: Option<String>,
    /// Ed25519 public key that `catalog_path` must verify against; the gateway refuses to start
    /// when it does not.
    #[serde(default)]
    pub catalog_pubkey_path: Option<String>,
    /// File the EWMA latency tracker is loaded from at start and saved to at shutdown.
    #[serde(default)]
    pub ewma_state_path: Option<String>,
    /// OTLP/HTTP traces URL to export `gen_ai` spans to. Off when unset.
    #[serde(default)]
    pub otlp_endpoint: Option<String>,
    /// Hosts the OTLP exporter may send to, over HTTPS (plain HTTP only to loopback). Empty
    /// allows loopback collectors only.
    #[serde(default)]
    pub otlp_allowed_hosts: Vec<String>,
    /// Virtual API keys. With none, the gateway binds only loopback addresses and rejects
    /// requests whose `Host` is not a loopback name.
    #[serde(default)]
    pub virtual_keys: Vec<VirtualKeyConfig>,
    /// Upstream endpoints.
    #[serde(default)]
    pub endpoints: Vec<EndpointConfig>,
}

fn default_bind() -> String {
    "127.0.0.1:8080".into()
}

fn default_ledger() -> String {
    ".connectllm/ledger.db".into()
}

fn default_pii() -> String {
    "pin_to_local_or_zdr".into()
}

fn default_true() -> bool {
    true
}

fn default_max_body_bytes() -> usize {
    8 * 1024 * 1024
}

fn default_body_read_timeout_secs() -> u64 {
    30
}

fn default_header_read_timeout_secs() -> u64 {
    15
}

fn default_request_timeout_secs() -> u64 {
    300
}

fn default_max_concurrent_requests() -> usize {
    256
}

fn default_response_write_timeout_secs() -> u64 {
    120
}

fn default_max_connections() -> usize {
    1024
}

fn default_live_models_min_interval_secs() -> u64 {
    10
}

fn default_upstream_connect_timeout_secs() -> u64 {
    10
}

fn default_upstream_timeout_secs() -> u64 {
    120
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            ledger_path: default_ledger(),
            ledger_key_path: None,
            pii_policy: default_pii(),
            require_auth: false,
            enable_passthrough: true,
            require_native_chat: false,
            #[cfg(feature = "response-cache")]
            enable_response_cache: false,
            cache: Default::default(),

            max_body_bytes: default_max_body_bytes(),
            body_read_timeout_secs: default_body_read_timeout_secs(),
            header_read_timeout_secs: default_header_read_timeout_secs(),
            request_timeout_secs: default_request_timeout_secs(),
            max_concurrent_requests: default_max_concurrent_requests(),
            response_write_timeout_secs: default_response_write_timeout_secs(),
            shutdown_drain_secs: None,
            max_connections: default_max_connections(),
            metrics_token_sha256: None,
            live_models_min_interval_secs: default_live_models_min_interval_secs(),
            fallback_pricing: None,
            anthropic_beta_allowlist: Vec::new(),
            upstream_proxy_url: None,
            upstream_ca_path: None,
            upstream_connect_timeout_secs: default_upstream_connect_timeout_secs(),
            upstream_timeout_secs: default_upstream_timeout_secs(),
            default_endpoint: None,
            catalog_path: None,
            catalog_pubkey_path: None,
            ewma_state_path: None,
            otlp_endpoint: None,
            otlp_allowed_hosts: Vec::new(),
            virtual_keys: Vec::new(),
            endpoints: Vec::new(),
        }
    }
}

/// Server-side limits applied by [`serve`](crate::serve) and the router.
///
/// The defaults match [`GatewayConfig::default`]; build one from a config with
/// [`GatewayConfig::server_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ServerLimits {
    /// Largest accepted request body, in bytes; larger bodies get 413.
    pub max_body_bytes: usize,
    /// Time allowed to receive the whole body after the headers; slower bodies get 408.
    pub body_read_timeout: Duration,
    /// Time allowed to receive the request line and headers, including keep-alive idle time.
    pub header_read_timeout: Duration,
    /// Time allowed from request headers to response headers; slower requests get 504.
    pub request_timeout: Duration,
    /// Requests served at once, streams included; more get 503 with `Retry-After: 1`.
    pub max_concurrent_requests: usize,
    /// Open client connections; further connections wait in the listen backlog.
    pub max_connections: usize,
    /// Time a response write may wait on a client that is not reading before
    /// [`serve_listener`](crate::serve_listener) closes the connection.
    pub response_write_timeout: Duration,
    /// Time [`serve_listener`](crate::serve_listener) lets in-flight requests finish after
    /// shutdown starts, before it cancels and settles them.
    pub shutdown_drain: Duration,
}

impl Default for ServerLimits {
    fn default() -> Self {
        GatewayConfig::default().server_limits()
    }
}

impl GatewayConfig {
    /// Checks values that serde accepts but the gateway cannot use.
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.pii_policy.as_str(),
            "disabled" | "pin_to_local_only" | "pin_to_local_or_zdr" | "block"
        ) {
            return Err("invalid pii_policy".into());
        }
        if [
            self.body_read_timeout_secs,
            self.header_read_timeout_secs,
            self.request_timeout_secs,
            self.upstream_timeout_secs,
            self.upstream_connect_timeout_secs,
            self.response_write_timeout_secs,
        ]
        .contains(&0)
        {
            return Err("timeouts must be positive".into());
        }
        let valid = |id: &str| {
            !id.is_empty()
                && id.len() <= 128
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
        };
        let mut endpoints = std::collections::HashSet::new();
        let builtins = crate::ProviderRegistry::with_builtins();
        let mut names = std::collections::HashSet::new();
        let mut catalog = None;
        for ep in &self.endpoints {
            if !valid(&ep.id) || !endpoints.insert(&ep.id) {
                return Err(format!("duplicate or invalid endpoint id `{}`", ep.id));
            }
            for (name, model) in &ep.models {
                model.entry(name, &ep.id)?;
                if name.trim().is_empty()
                    || !names.insert(name)
                    || connectllm_engine::ewma::parse_virtual_route(name).is_some()
                    || catalog
                        .get_or_insert_with(connectllm_engine::catalog::Catalog::builtin)
                        .resolve(name)
                        .is_some()
                {
                    return Err(format!("duplicate, reserved or invalid model `{name}`"));
                }
            }
            if builtins.has_protocol(&ep.protocol) {
                ep.validate_builtin()?;
            }
        }
        #[cfg(feature = "response-cache")]
        {
            let cache = &self.cache.responses;
            cache.validate()?;
            if self.enable_response_cache && cache.mode != Reuse::Off {
                return Err("use either enable_response_cache or cache.responses.mode".into());
            }
            if cache.sqlite_path.as_ref() == Some(&self.ledger_path) {
                return Err("cache and ledger require different paths".into());
            }
            for id in cache.revisions.keys() {
                if !endpoints.contains(id) {
                    return Err(format!("unknown response cache endpoint `{id}`"));
                }
            }
        }
        if self
            .default_endpoint
            .as_ref()
            .is_some_and(|e| !endpoints.contains(e))
        {
            return Err("unknown default_endpoint".into());
        }
        let mut ids = std::collections::HashSet::new();
        let mut seen = std::collections::HashSet::new();
        for key in &self.virtual_keys {
            if !valid(&key.id) || !ids.insert(&key.id) {
                return Err(format!("duplicate or invalid key id `{}`", key.id));
            }
            if key.allowed_endpoints.iter().any(|e| !endpoints.contains(e)) {
                return Err(format!("unknown endpoint for key `{}`", key.id));
            }
            if !is_sha256_hex(&key.key_sha256) {
                return Err(format!(
                    "virtual key `{}`: `key_sha256` must be 64 hex characters (use `connectllm keygen`)",
                    key.id
                ));
            }
            if key.max_concurrent == Some(0) {
                return Err(format!(
                    "virtual key `{}`: `max_concurrent` must be greater than 0",
                    key.id
                ));
            }
            if !seen.insert(key.key_sha256.to_ascii_lowercase()) {
                return Err(format!(
                    "virtual key `{}` has the same hash as another key",
                    key.id
                ));
            }
        }
        if let Some(token) = &self.metrics_token_sha256
            && !is_sha256_hex(token)
        {
            return Err("`metrics_token_sha256` must be 64 hex characters".into());
        }
        if self.require_native_chat && !self.enable_passthrough {
            return Err("require_native_chat needs enable_passthrough".into());
        }
        if self.max_body_bytes > 128 * 1024 * 1024
            || self.max_connections > tokio::sync::Semaphore::MAX_PERMITS
            || self.max_concurrent_requests > tokio::sync::Semaphore::MAX_PERMITS
        {
            return Err("configured limit exceeds server capacity".into());
        }
        if self.max_body_bytes == 0
            || self.max_concurrent_requests == 0
            || self.max_connections == 0
        {
            return Err(
                "`max_body_bytes`, `max_concurrent_requests` and `max_connections` must be greater than 0"
                    .into(),
            );
        }
        Ok(())
    }

    /// The [`ServerLimits`] these settings describe, with second counts turned into durations.
    pub fn server_limits(&self) -> ServerLimits {
        ServerLimits {
            max_body_bytes: self.max_body_bytes,
            body_read_timeout: Duration::from_secs(self.body_read_timeout_secs),
            header_read_timeout: Duration::from_secs(self.header_read_timeout_secs),
            request_timeout: Duration::from_secs(self.request_timeout_secs),
            max_concurrent_requests: self.max_concurrent_requests,
            max_connections: self.max_connections,
            response_write_timeout: Duration::from_secs(self.response_write_timeout_secs),
            shutdown_drain: Duration::from_secs(
                self.shutdown_drain_secs
                    .unwrap_or(self.request_timeout_secs),
            ),
        }
    }

    /// Transport settings for upstream calls, applied to every endpoint.
    pub fn transport_config(&self) -> Result<TransportConfig, String> {
        let root_ca_pem = match &self.upstream_ca_path {
            Some(path) => Some(
                std::fs::read(path)
                    .map_err(|err| format!("failed reading `upstream_ca_path` `{path}`: {err}"))?,
            ),
            None => None,
        };
        Ok({
            let mut config = TransportConfig::default();
            config.connect_timeout = Duration::from_secs(self.upstream_connect_timeout_secs);
            config.request_timeout = Duration::from_secs(self.upstream_timeout_secs);
            config.proxy_url = self.upstream_proxy_url.clone();
            config.root_ca_pem = root_ca_pem;
            config
        })
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    #[test]
    fn reject_ambiguous_policy() {
        assert!(serde_json::from_str::<GatewayConfig>(r#"{"pii_polcy":"block"}"#).is_err());
        let mut cfg = GatewayConfig {
            virtual_keys: vec![
                VirtualKeyConfig::from_plaintext("same", "one"),
                VirtualKeyConfig::from_plaintext("same", "two"),
            ],
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        cfg.virtual_keys.pop();
        cfg.virtual_keys[0].allowed_endpoints.push("unknown".into());
        assert!(cfg.validate().is_err());
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    #[test]
    fn provider_options_must_match_the_factory() {
        let mut cfg = GatewayConfig::default();
        cfg.endpoints.push(EndpointConfig {
            id: "prod".into(),
            protocol: "openai_chat".into(),
            project: Some("project".into()),
            ..Default::default()
        });
        assert!(cfg.validate().unwrap_err().contains("vertex_generate"));
        cfg.endpoints[0].protocol = "vertex_generate".into();
        assert!(cfg.validate().is_ok());
        cfg.endpoints[0].auth_env = Some("TOKEN".into());
        assert!(cfg.validate().is_err());
        cfg.endpoints[0].protocol = "custom".into();
        assert!(cfg.validate().is_ok());
    }
}
