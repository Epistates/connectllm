//! One Rust client for hosted and local LLMs.
//!
//! `connectllm` is the crate applications depend on. It re-exports the provider-neutral types of
//! [`connectllm_core`] as [`core`] and the client of [`connectllm_engine`] as [`engine`], and adds
//! a [`prelude`]. OpenAI, Anthropic, Gemini, Vertex AI, Bedrock, Azure OpenAI, OpenAI-compatible
//! hosts and local runtimes (Ollama, LM Studio, llama.cpp, vLLM) share one request and response
//! model. Chat supports custom middleware and retries. Other operations use dedicated guards.
//! TLS is `rustls`; OpenSSL is never linked.
//!
//! # Cargo features
//!
//! Each feature turns on the `connectllm-engine` feature of the same name. The default set is
//! `openai`, `anthropic`, `gemini` and `local`; turn defaults off to build only what you use.
//!
//! - `openai` *(default)*: OpenAI Responses and Chat Completions, Azure OpenAI with an API key,
//!   and the OpenAI-compatible hosted providers in [`prelude::Provider`] (Groq, DeepSeek,
//!   Together, Fireworks, xAI).
//! - `anthropic` *(default)*: Anthropic Messages.
//! - `gemini` *(default)*: Google Gemini (AI Studio).
//! - `local` *(default)*: Ollama, LM Studio, llama.cpp and vLLM lifecycles and discovery.
//! - `gemini-interactions`: the Gemini Interactions API, opt-in next to `generateContent`
//!   (turns on `gemini`).
//! - `vertex`: Google Vertex AI (turns on `gemini` and `gcp-auth`).
//! - `bedrock`: AWS Bedrock Converse and Claude InvokeModel, embeddings and rerank (turns on
//!   `aws-auth` and `anthropic`).
//! - `aws-auth`: AWS SigV4 signing and the AWS credential chain.
//! - `gcp-auth`: GCP Application Default Credentials and service-account JWTs.
//! - `azure-auth`: the Azure Entra ID token source.
//! - `batch`: provider batch APIs, `LocalBatchSpool`, and the S3 and GCS blob stagers.
//! - `hf-cache`: the Hugging Face hub cache scanner.
//! - `vcr`: VCR cassette record and replay.
//! - `tower`: `TowerChatService`, the client as a `tower::Service`.
//!
//! Interceptors, routing, the catalog, PII scanning, schema-aligned parsing
//! ([`engine::sap`]), the rerank adapter and in-process adapters are always built.
//!
//! # Where items live
//!
//! [`prelude`] holds what a typical application uses to configure a client, send and stream
//! chat requests, and handle errors. Every other item has one path: IR types, errors and traits
//! at the root of [`core`] (`connectllm::core::EmbeddingRequest`), the client at the root of
//! [`engine`], and the engine's subsystems in their modules
//! (`connectllm::engine::interceptor::RetryInterceptor`, `connectllm::engine::protocols::AnthropicAdapter`).
//!
//! # Quick Start (Chat & Cancellation)
//!
//! ```no_run
//! # #[cfg(feature="openai")]
//! # mod example {
//! use connectllm::prelude::*;
//! use std::sync::Arc;
//!
//! async fn run_chat() -> Result<String, LlmError> {
//!     let signer = Arc::new(BearerAuthSigner::from_env(
//!         "OPENAI_API_KEY",
//!         TrustedHostPolicy::https_hosts(["api.openai.com"]),
//!     )?);
//!
//!     let client = Client::builder()
//!         .with_openai_responses("openai", "https://api.openai.com/v1", signer)?
//!         .build();
//!
//!     let ctx = CallContext::pinned("openai", "gpt-5.4-mini")
//!         .with_cancel(CancellationToken::new());
//!     let req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("Explain zero-copy parsing.")])
//!         .with_system("Be concise.")
//!         .with_max_output_tokens(256);
//!
//!     let resp = client.chat(&ctx, req).await?;
//!     Ok(resp.text())
//! }
//! # }
//! ```
//!
//! # Local-First Routing, Rerank & Virtual Aliases
//!
//! ```no_run
//! # #[cfg(all(feature="openai",feature="local"))]
//! # mod example {
//! use connectllm::prelude::*;
//!
//! async fn route_local_or_cloud() -> Result<ChatResponse, LlmError> {
//!     let api_key = std::env::var("DEEPSEEK_API_KEY").unwrap_or_default();
//!     let client = Client::builder()
//!         .with_ollama("local-ollama", "http://127.0.0.1:11434")?
//!         .with_provider("deepseek", Provider::DEEPSEEK, api_key)?
//!         .with_pii_policy(PiiPolicy::PinToLocalOrZdr)
//!         .build();
//!
//!     let ctx = CallContext::smart(SmartStrategy::LocalFirst)
//!         .with_fallback_chain(vec![
//!             ("local-ollama".into(), "llama3.2".into()),
//!             ("deepseek".into(), "deepseek-flash".into()),
//!         ]);
//!     let req = ChatRequest::new("route:local-first", vec![Message::user("Summarize status.")]);
//!     client.chat(&ctx, req).await
//! }
//! # }
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// Compiles the README examples as doctests so they cannot drift from the API.
#[cfg(all(doctest, feature = "openai", feature = "local"))]
#[doc = include_str!(env!("CONNECTLLM_README"))]
struct ReadmeDoctests;

/// `connectllm-core`: IR types, errors, capabilities and model traits, all at its root.
pub use connectllm_core as core;
/// `connectllm-engine`: the client at its root, and each subsystem in its own module.
pub use connectllm_engine as engine;
#[cfg(feature = "openai-native")]
pub use connectllm_engine::openai;

/// What a typical application needs to configure a client, send and stream chat requests, and
/// handle errors. Everything else is at its one path under [`core`] or [`engine`].
pub mod prelude {
    pub use connectllm_core::{
        AuthSigner, CallContext, CancellationToken, ChatRequest, ChatResponse, ContentBlock,
        ErrorDisposition, FinishReason, LlmError, Message, ReasoningConfig, ReasoningEffort,
        ResponseFormat, Role, SecretString, SmartStrategy, StreamAccumulator, StreamEvent,
        ToolChoice, ToolDefinition, TrustedHostPolicy, Usage,
    };
    #[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
    pub use connectllm_engine::Provider;
    pub use connectllm_engine::auth::{BearerAuthSigner, HeaderAuthSigner, NoAuthSigner};
    pub use connectllm_engine::pii::PiiPolicy;
    pub use connectllm_engine::transport::TransportConfig;
    pub use connectllm_engine::{
        CachePolicy, Client, ClientBuilder, EndpointEntry, PromptCache, ProviderPlugin,
    };
}
