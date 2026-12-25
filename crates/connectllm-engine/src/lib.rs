//! Embeddable LLM execution engine for ConnectLLM.
//!
//! `connectllm-engine` runs LLM calls in-process: a [`Client`], configured through
//! [`ClientBuilder`], sends requests straight to cloud and local inference runtimes over a
//! `rustls` HTTP transport, with no proxy in between. Requests and responses use the
//! provider-neutral IR from `connectllm-core`, and each endpoint's protocol adapter translates
//! that IR to and from the provider's wire format.
//!
//! The engine provides:
//!
//! - **An interceptor chain** around chat calls ([`interceptor`]). By default the client installs
//!   cancellation, a budget guard that reserves spend before dispatch and settles it afterwards,
//!   and a retry interceptor that retries only before the first response byte, with jittered
//!   backoff. Concurrency limits, tracing and VCR record and replay are opt-in.
//! - **Protocol adapters** ([`protocols`]) for OpenAI Responses and Chat Completions (with Azure
//!   OpenAI and the OpenAI-compatible hosted providers), Anthropic Messages, Google Gemini and
//!   Vertex AI, AWS Bedrock Converse (including the binary EventStream framing), batch APIs,
//!   HTTP rerank services (Cohere, Jina, Voyage, vLLM, TEI), and models hosted in-process.
//! - **Local runtimes**: lifecycle and discovery for Ollama, LM Studio, llama.cpp and vLLM,
//!   including reported memory use, and a disk-backed local batch spool.
//! - **Credentials and request signing**: static and rotating bearer and header signers
//!   ([`auth`]), each bound to a trusted-host policy that it signs for, plus AWS SigV4 with the
//!   AWS credential chain, GCP Application Default Credentials and Azure Entra ID tokens
//!   (`cloud_auth`).
//! - **Routing and governance**: a model [`catalog`] with prices and capabilities (optionally
//!   Ed25519-signed), per-route moving averages of time to first token, throughput, error rate
//!   and cache hit rate that drive virtual routes such as `route:fastest` and `<model>:nitro`
//!   ([`ewma`]), and a PII and secret scanner whose policy can
//!   block a request or pin it to local or zero-data-retention endpoints ([`pii`]).
//!
//! # Cargo features
//!
//! Providers and heavy subsystems are opt-in, so a build compiles only what it uses. The default
//! set is `openai`, `anthropic`, `gemini` and `local`.
//!
//! - `openai`: OpenAI Responses and Chat Completions, Azure OpenAI with an API key, and the
//!   OpenAI-compatible hosted providers in `Provider` (Groq, DeepSeek, Together, Fireworks, xAI).
//! - `anthropic`: Anthropic Messages.
//! - `gemini`: Google Gemini (AI Studio).
//! - `local`: Ollama, LM Studio, llama.cpp and vLLM lifecycles and discovery. Their chat goes
//!   through the OpenAI Chat Completions codec, which `local` builds without `openai`.
//! - `vertex`: Google Vertex AI (turns on `gemini` and `gcp-auth`).
//! - `bedrock`: AWS Bedrock Converse, EventStream, embeddings and rerank (turns on `aws-auth`).
//! - `aws-auth`: AWS SigV4 signing and the AWS credential chain.
//! - `gcp-auth`: GCP Application Default Credentials and service-account JWTs.
//! - `azure-auth`: the Azure Entra ID token source.
//! - `batch`: provider batch APIs, `LocalBatchSpool`, and the S3 (with `aws-auth`) and GCS (with
//!   `gcp-auth`) blob stagers. Without it, endpoints register no `BatchModel`; the client's batch
//!   methods still route to any `BatchModel` you register yourself.
//! - `hf-cache`: the Hugging Face hub cache scanner.
//! - `vcr`: VCR cassette record and replay.
//! - `tower`: `TowerChatService`, the client as a `tower::Service`.
//!
//! The interceptors, transport, routing, catalog, EWMA tracker, PII scanner, schema helpers,
//! schema-aligned parsing ([`sap`]), [`protocols::HttpRerankAdapter`] and
//! [`protocols::InProcessModelAdapter`] are always built.
//!
//! # Where items live
//!
//! Every public item has exactly one path. The crate root holds the client: [`Client`],
//! [`ClientBuilder`], [`EndpointEntry`], [`LocalRoutingThresholds`], [`ProviderPlugin`] and the
//! `Provider` presets. Everything else lives in the public module for its subsystem and is not
//! re-exported at the root: signers in [`auth`], interceptors in [`interceptor`], the HTTP
//! transport in [`transport`], adapters and local runtimes in [`protocols`], cloud credentials and
//! blob stagers in `cloud_auth`, and so on. The IR types, errors and traits come from
//! `connectllm-core`, whose items are all at its root.

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod accounting;
pub mod auth;
#[cfg(feature = "batch")]
pub mod batch;
mod cache_policy;
pub mod catalog;
#[cfg(feature = "openai-native")]
pub mod openai;
pub use cache_policy::{CachePolicy, PromptCache};
mod client;
#[cfg(any(feature = "aws-auth", feature = "gcp-auth", feature = "azure-auth"))]
pub mod cloud_auth;
mod crypto;
pub mod ewma;
#[cfg(feature = "hf-cache")]
pub mod hf_cache;
pub mod interceptor;
pub mod pii;
pub mod protocols;
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
mod provider;
pub mod sap;
pub mod schema;
#[cfg(any(feature = "anthropic", feature = "aws-auth", feature = "gcp-auth"))]
mod time;
#[cfg(feature = "tower")]
pub mod tower_compat;
pub mod transport;
#[cfg(feature = "vcr")]
pub mod vcr;

#[cfg(test)]
mod tests;

pub use client::{
    ChatRoutePreview, Client, ClientBuilder, DEFAULT_DISCOVERY_TTL, EndpointEntry,
    LocalRoutingThresholds, ProviderPlugin, estimate_chat_input_tokens, estimate_text_tokens,
};
#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub use provider::Provider;
