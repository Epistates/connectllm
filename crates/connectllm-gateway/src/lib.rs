//! Multi-dialect HTTP and Server-Sent Events gateway for ConnectLLM, built on Axum.
//!
//! The gateway puts a `connectllm_engine::Client` behind the OpenAI, Anthropic and Gemini HTTP
//! APIs, so existing SDKs and tools can call any configured backend. It also runs as a local
//! developer daemon through `connectllm serve`. Its ledger stores no prompts or completions. Optional response caching retains completions in memory.
//!
//! - **Ingress dialects**: `/v1/responses` (OpenAI Responses), `/v1/chat/completions` (OpenAI
//!   Chat), `/v1/messages` (Anthropic Messages), `/v1beta/models/{model}:{action}` (Gemini
//!   `generateContent`, `streamGenerateContent`, `countTokens`, `embedContent`),
//!   `/v1/messages/count_tokens`, `/v1/responses/input_tokens`, `/v1/responses/{id}` and
//!   `/v1/responses/{id}/cancel` (background responses on a native upstream), `/v1/embeddings`, `/v1/rerank`,
//!   `/v1/models`, plus `/v1/admin/ledger`, `/metrics`, `/healthz` and `/readyz`.
//! - **Same-dialect pass-through** requires one eligible native raw target, an unchanged
//!   model and enabled pass-through. The gateway filters headers and can request streaming
//!   usage from Chat Completions. It meters both unary and streaming responses.
//! - **Governance and accounting**: virtual keys ([`VirtualKeyStore`]; 256-bit random keys stored
//!   as SHA-256 and looked up by hash), model and endpoint allowlists, requests-per-minute and
//!   tokens-per-minute limits, microdollar budgets reserved before dispatch and settled on
//!   completion, per-key concurrency caps, a PII egress policy, and a WAL-mode SQLite
//!   [`AuditLedger`], locked to one writing process, whose rows are chained with HMAC-SHA256
//!   and hold no prompts or plaintext secrets.
//! - **Errors** use each dialect's own error body, so the OpenAI, Anthropic and Gemini SDKs
//!   parse them, with `Retry-After` on every retryable 429 and 503.
//! - **Telemetry**: Prometheus text metrics (`GET /metrics`), structured `gen_ai.*` `tracing`
//!   events, and a non-blocking, bounded [`OtlpExporter`] that sends `gen_ai` spans as OTLP/JSON.
//!
//! To run it, build a client (for example with [`ProviderRegistry::apply_endpoints`] from a
//! [`GatewayConfig`]), wrap it in a [`GatewayState`] with a [`VirtualKeyStore`] and an
//! [`AuditLedger`], then call [`serve`] or mount [`build_router`] in your own server.
//!
//! Every public item is at the crate root, and that is its only path: the source files are
//! private modules.

#![forbid(unsafe_code)]

mod auth;
mod config;
mod dialects;
mod error;
mod ledger;
mod metering;
mod otel;
mod registry;
mod server;
mod wire;

pub use auth::{VirtualKeyConfig, VirtualKeyStore};
#[cfg(feature = "redis-cache")]
pub use config::RedisCacheConfig;
pub use config::{
    Affinity, CacheConfig, EndpointConfig, GatewayConfig, ModelDeclaration, ServerLimits,
};
#[cfg(feature = "response-cache")]
pub use config::{ResponseCacheConfig, Reuse};
pub use error::GatewayError;
pub use ledger::{
    AuditEntry, AuditLedger, ChainStatus, KeySpendSummary, LEDGER_KEY_ENV, LEDGER_SCHEMA_VERSION,
    LedgerError, LedgerHead, LedgerKey, PendingSpend, VerifyMode,
};
pub use otel::{GatewayMetrics, MAX_MODEL_LABEL_LEN, OtlpExporter};
pub use registry::{EndpointFactory, ProviderRegistry, signer_for_endpoint};
pub use server::{GatewayState, build_router, serve, serve_listener};

#[cfg(test)]
mod tests;
