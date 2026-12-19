//! Build a backend once and register it with the SDK or gateway.
//! Disable default features for a new wire protocol without Chat Completions.
pub use connectllm_core as core;
pub use connectllm_core::{
    AuthSigner, ChatModel, ChatRequest, ChatResponse, ErrorDisposition, LlmError,
    ModelCapabilities, ModelPricing, StreamAccumulator, StreamEvent, TrustedHostPolicy, Usage,
    WireProtocol,
};
pub use connectllm_engine as engine;
pub use connectllm_engine::{Client, ClientBuilder, EndpointEntry, PromptCache, ProviderPlugin};
pub use engine::auth::{BearerAuthSigner, HeaderAuthSigner, NoAuthSigner};
pub use engine::catalog::{Catalog, CatalogModelEntry};
#[cfg(feature = "openai")]
pub use engine::protocols::{MaxTokensField, OpenAiChatAdapter};
pub use engine::protocols::{SseFrame, SseParser, parse_usage};
pub use engine::transport::{HttpTransport, TransportConfig};

/// Validate the common invariants before encoding a provider-specific request.
/// Unknown limits (zero) place no restriction on the request.
pub fn validate_chat(
    req: &ChatRequest,
    caps: &ModelCapabilities,
    stream: bool,
) -> Result<(), LlmError> {
    use connectllm_core::CapabilityLevel::Unsupported;
    if req.model.trim().is_empty() || req.messages.is_empty() {
        return Err(LlmError::invalid_request(
            "chat requires a model and messages",
        ));
    }
    if stream && caps.streaming == Unsupported {
        return Err(LlmError::unsupported("streaming", "provider", &req.model));
    }
    if !req.tools.is_empty() && caps.tools == Unsupported {
        return Err(LlmError::unsupported("tools", "provider", &req.model));
    }
    if req.max_output_tokens.is_some_and(|n| {
        n == 0 || (caps.max_output_tokens > 0 && u64::from(n) > caps.max_output_tokens)
    }) {
        return Err(LlmError::invalid_request(
            "output allowance outside model limits",
        ));
    }
    Ok(())
}

/// Decode complete SSE frames from arbitrary byte chunks, keeping provider
/// event names and data together. Callers must still check for a terminal event.
#[derive(Default)]
pub struct EventDecoder(SseParser);
impl EventDecoder {
    /// Pass an upstream chunk to a protocol-specific decoder.
    pub fn push(
        &mut self,
        bytes: &[u8],
        mut decode: impl FnMut(SseFrame) -> Result<(), LlmError>,
    ) -> Result<(), LlmError> {
        let (frames, error) = self.0.push_bytes_partial(bytes);
        for frame in frames {
            decode(frame)?
        }
        if error.is_some() {
            return Err(LlmError::transient("SSE event too large"));
        }
        Ok(())
    }
}

/// Normalize a provider reporting uncached input separately. Includes both cache buckets once.
pub fn split_usage(uncached: u64, read: u64, written: u64, output: u64) -> Usage {
    let mut usage = Usage::default();
    usage.reported = true;
    usage.input_tokens = uncached.saturating_add(read).saturating_add(written);
    usage.cached_input_tokens = Some(read);
    usage.cache_write_tokens = Some(written);
    usage.output_tokens = output;
    usage
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_fragmented_events_and_normalizes_usage() {
        let mut d = EventDecoder::default();
        let mut seen = Vec::new();
        for b in "data: café\n\n".as_bytes() {
            d.push(&[*b], |f| {
                seen.push(f.data);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(seen, ["café"]);
        assert_eq!(split_usage(4, 6, 7, 2).input_tokens, 17);
    }
}
