//! Tests of crate-private code: the wire codecs and stream decoders, the batch, cloud
//! credential and Hugging Face cache parsers, and transport helpers. They were integration
//! tests until those helpers stopped being public; each file keeps the name of the
//! integration test file it came from and that file's required cargo features.

use crate::transport::{HttpTransport, TransportConfig};

#[path = "../../tests/common/mod.rs"]
mod common;

/// A transport with default settings, for adapters whose tests never send a request. Unused
/// when no test file that needs it has its features enabled.
#[allow(dead_code)]
fn dummy_transport() -> HttpTransport {
    HttpTransport::new(TransportConfig::default()).unwrap()
}

#[cfg(all(feature = "anthropic", feature = "bedrock", feature = "openai"))]
mod anthropic_context;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "local",
    feature = "bedrock",
    feature = "batch"
))]
mod api_coverage;
#[cfg(all(
    feature = "openai",
    feature = "aws-auth",
    feature = "gcp-auth",
    feature = "azure-auth",
    feature = "bedrock",
    feature = "vertex",
    feature = "batch"
))]
mod aws_and_providers;
#[cfg(feature = "bedrock")]
mod bedrock_fidelity;
#[cfg(feature = "bedrock")]
mod bedrock_invoke;
#[cfg(all(feature = "anthropic", feature = "openai"))]
mod block_extras;
#[cfg(feature = "anthropic")]
mod citations;
#[cfg(all(feature = "anthropic", feature = "bedrock"))]
mod claude_rules;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock",
    feature = "vertex",
    feature = "batch"
))]
mod cloud_adapters_and_batch;
#[cfg(any(feature = "aws-auth", feature = "gcp-auth", feature = "azure-auth"))]
mod cloud_credentials;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "local",
    feature = "bedrock"
))]
mod conformance_protocols;
#[cfg(feature = "gemini-interactions")]
mod gemini_interactions;
#[cfg(all(feature = "vertex", feature = "local"))]
mod google_and_local;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "local",
    feature = "vertex",
    feature = "hf-cache"
))]
mod hf_cache_and_token_count;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini-interactions",
    feature = "local"
))]
mod in_place_system;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "local",
    feature = "bedrock",
    feature = "vertex"
))]
mod model_discovery;
#[cfg(feature = "openai")]
mod openai_wire;
#[cfg(all(feature = "gcp-auth", feature = "vcr"))]
mod pipeline_and_security;
#[cfg(all(feature = "anthropic", feature = "bedrock"))]
mod preserved_thinking;
#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "local",
    feature = "bedrock",
    feature = "vertex"
))]
mod protocol_regressions;
#[cfg(all(feature = "openai", feature = "bedrock", feature = "gemini"))]
mod provider_betas;
#[cfg(any(feature = "openai", feature = "anthropic"))]
mod tool_changes;
