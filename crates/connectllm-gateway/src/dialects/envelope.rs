//! A reversible envelope for reasoning state that crosses APIs.
//!
//! A client of one API served by another provider receives that provider's reasoning state
//! (an Anthropic or Bedrock signature, OpenAI encrypted reasoning, a Gemini thought signature)
//! in its own API's field: Anthropic `thinking.signature` (or `redacted_thinking.data`),
//! Responses `reasoning.encrypted_content`, Gemini `thoughtSignature`. Chat Completions has no
//! such field. The gateway wraps the foreign state in an envelope there and unwraps it when the
//! client sends the history back, so the provider that issued it gets its original bytes and
//! item id. State issued by the client's own API is never wrapped.
//!
//! The envelope is standard base64 of `connectllm.reasoning.v1:` followed by JSON
//! `{"provider", "kind", "payload", "item_id"?, "summary"?}`. `summary` holds the block's
//! summary parts when the client's API has no parts (Anthropic, Gemini): the client sees them
//! joined into one text, and the provider gets the same parts back, since OpenAI drops a
//! reasoning item whose summary changed. It has to be base64 itself because Gemini SDKs
//! hold `thoughtSignature` as bytes: they decode it and encode it again (the Python SDK with the
//! URL-safe alphabet), so [`unwrap`] accepts either alphabet, with or without padding. The
//! 24-byte marker keeps the version in the data and gives every envelope the same 32-character
//! prefix.
//!
//! An envelope is not authenticated: a client can write one. It can only name state the client
//! could send to that provider's own API, and the gateway drops an unwrapped token whose
//! provider is not one the request is routed to ([`drop_unroutable`]).

use base64::Engine as _;
use base64::engine::DecodePaddingMode;
use base64::engine::general_purpose::{GeneralPurpose, GeneralPurposeConfig, STANDARD};
use connectllm_core::{ChatRequest, ContentBlock, OpaqueToken, WireProtocol};
use serde::{Deserialize, Serialize};

const MARKER: &[u8] = b"connectllm.reasoning.v1:";

/// The base64 of [`MARKER`], which every envelope starts with in either alphabet (it has no
/// `+` or `/`).
const PREFIX: &str = "Y29ubmVjdGxsbS5yZWFzb25pbmcudjE6";

/// Whether a raw request body may hold an envelope. Such a request is translated rather than
/// passed through, so the envelope is unwrapped before anything reaches a provider.
pub(crate) fn mentions_envelope(body: &[u8]) -> bool {
    body.windows(PREFIX.len()).any(|w| w == PREFIX.as_bytes())
}

/// The protocol name reasoning tokens from an endpoint of `protocol` carry, if it issues any
/// the gateway knows of.
pub(crate) fn token_protocol(protocol: WireProtocol) -> Option<&'static str> {
    match protocol {
        WireProtocol::OpenResponses => Some("open_responses"),
        // InvokeModel returns the Messages API's own thinking signatures.
        WireProtocol::AnthropicMessages | WireProtocol::BedrockInvoke => Some("anthropic"),
        WireProtocol::GeminiGenerate | WireProtocol::VertexGenerate => Some("gemini"),
        WireProtocol::BedrockConverse => Some("bedrock"),
        _ => None,
    }
}

/// Standard alphabet, padding optional.
const LENIENT: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    /// A signature or encrypted reasoning on a visible reasoning block.
    Signature,
    /// The opaque payload of a redacted reasoning block (Anthropic `redacted_thinking`).
    Redacted,
}

#[derive(Debug, Serialize, Deserialize)]
struct Envelope {
    provider: String,
    kind: Kind,
    payload: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    item_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    summary: Vec<String>,
}

/// What an envelope held besides the token.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Wrapped {
    /// The block was redacted.
    pub redacted: bool,
    /// The block's summary parts, when the client's API could not carry them.
    pub summary: Vec<String>,
}

/// The value a client of the API whose tokens are named `client_protocol` sees for `token`:
/// the token itself when that API issued it, else an envelope carrying `summary` too. `None`
/// for a token with nothing to carry.
pub(super) fn render(
    client_protocol: &str,
    token: &OpaqueToken,
    redacted: bool,
    summary: &[String],
) -> Option<String> {
    if token.protocol == client_protocol {
        return (!token.value.is_empty()).then(|| token.value.clone());
    }
    wrap_with_summary(token, redacted, summary)
}

/// `token` in an envelope, or `None` when it holds neither a payload nor an item id.
#[cfg(test)]
pub(super) fn wrap(token: &OpaqueToken, redacted: bool) -> Option<String> {
    wrap_with_summary(token, redacted, &[])
}

/// `token` and the block's summary parts in an envelope, or `None` when the token holds
/// neither a payload nor an item id.
fn wrap_with_summary(token: &OpaqueToken, redacted: bool, summary: &[String]) -> Option<String> {
    if token.value.is_empty() && token.item_id.is_none() {
        return None;
    }
    let envelope = Envelope {
        provider: token.protocol.clone(),
        kind: if redacted {
            Kind::Redacted
        } else {
            Kind::Signature
        },
        payload: token.value.clone(),
        item_id: token.item_id.clone(),
        summary: summary.to_vec(),
    };
    let mut bytes = MARKER.to_vec();
    bytes.extend(serde_json::to_vec(&envelope).ok()?);
    Some(STANDARD.encode(bytes))
}

/// The token in `raw` and whether it came from a redacted block, when `raw` is an envelope.
#[cfg(test)]
pub(crate) fn unwrap(raw: &str) -> Option<(OpaqueToken, bool)> {
    open(raw).map(|(token, wrapped)| (token, wrapped.redacted))
}

/// The token in `raw` and what came with it, when `raw` is an envelope.
pub(crate) fn open(raw: &str) -> Option<(OpaqueToken, Wrapped)> {
    // Cheap rejection first: every envelope starts with the base64 of the marker.
    if !raw.starts_with(PREFIX) {
        return None;
    }
    let normalized: String = raw
        .trim_end_matches('=')
        .chars()
        .map(|c| match c {
            '-' => '+',
            '_' => '/',
            c => c,
        })
        .collect();
    let bytes = LENIENT.decode(normalized).ok()?;
    let envelope: Envelope = serde_json::from_slice(bytes.strip_prefix(MARKER)?).ok()?;
    if envelope.provider.is_empty() {
        return None;
    }
    let mut token = OpaqueToken::new(envelope.provider, envelope.payload);
    token.item_id = envelope.item_id;
    let wrapped = Wrapped {
        redacted: envelope.kind == Kind::Redacted,
        summary: envelope.summary,
    };
    Some((token, wrapped))
}

/// The reasoning state in `raw`, a signature field sent by a client of the API whose tokens are
/// named `client_protocol`: the unwrapped token with what came with it when `raw` is an
/// envelope, else the API's own token with `None`.
pub(super) fn parse(client_protocol: &str, raw: &str) -> (OpaqueToken, Option<Wrapped>) {
    match open(raw) {
        Some((token, wrapped)) => (token, Some(wrapped)),
        None => (OpaqueToken::new(client_protocol, raw), None),
    }
}

/// Restores a reasoning block's summary parts from its envelope: the parts replace the text
/// the client saw, which was those parts joined.
pub(super) fn restore_summary(block: &mut connectllm_core::ReasoningBlock, summary: Vec<String>) {
    if !summary.is_empty() {
        block.summary = summary;
        block.text = None;
    }
}

/// Removes the reasoning state the client's API did not issue (so the gateway unwrapped it
/// from an envelope) when it names a provider other than those in `routed`, the token
/// protocols of the endpoints the request may go to. Such state could only be rejected, or
/// replayed to a provider that did not issue it, so it is handled like any signature the
/// upstream cannot replay: the block keeps its text without a signature, and a redacted block
/// (nothing but its payload) is removed. Returns how many were dropped.
pub(crate) fn drop_unroutable(
    req: &mut ChatRequest,
    client_protocol: &str,
    routed: &[&str],
) -> usize {
    let mut dropped = 0;
    for message in &mut req.messages {
        message.content.retain_mut(|block| {
            let ContentBlock::Reasoning(rb) = block else {
                return true;
            };
            let Some(sig) = &rb.signature else {
                return true;
            };
            if sig.protocol == client_protocol || routed.contains(&sig.protocol.as_str()) {
                return true;
            }
            dropped += 1;
            rb.signature = None;
            !rb.redacted
        });
    }
    dropped
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;

    #[test]
    fn envelopes_round_trip_in_either_base64_alphabet() {
        let token = OpaqueToken::new("open_responses", "gAAA+/enc==").with_item_id("rs_1");
        let wrapped = wrap(&token, false).unwrap();
        assert!(wrapped.starts_with(PREFIX));
        assert_eq!(STANDARD.encode(MARKER), PREFIX);
        assert!(mentions_envelope(
            format!("{{\"signature\":\"{wrapped}\"}}").as_bytes()
        ));
        assert_eq!(unwrap(&wrapped), Some((token.clone(), false)));
        // As a Gemini SDK re-encodes a `bytes` field.
        let bytes = STANDARD.decode(&wrapped).unwrap();
        assert_eq!(
            unwrap(&URL_SAFE_NO_PAD.encode(&bytes)),
            Some((token, false))
        );

        let redacted = OpaqueToken::new("bedrock", "opaque");
        let wrapped = wrap(&redacted, true).unwrap();
        assert_eq!(unwrap(&wrapped), Some((redacted, true)));
    }

    #[test]
    fn native_tokens_and_other_values_are_not_envelopes() {
        let own = OpaqueToken::new("anthropic", "EqQBCkYIBxgCKkD");
        assert_eq!(
            render("anthropic", &own, false, &[]).as_deref(),
            Some("EqQBCkYIBxgCKkD")
        );
        for raw in ["", "EqQBCkYIBxgCKkD", PREFIX, "not base64!"] {
            assert_eq!(unwrap(raw), None, "{raw}");
            assert_eq!(
                parse("anthropic", raw),
                (OpaqueToken::new("anthropic", raw), None)
            );
        }
        assert_eq!(wrap(&OpaqueToken::new("gemini", ""), false), None);
    }

    #[test]
    fn state_for_a_provider_the_request_is_not_routed_to_is_dropped() {
        use connectllm_core::{Message, ReasoningBlock, Role};
        let signed = |protocol: &str, redacted: bool| {
            let mut rb = ReasoningBlock::text(if redacted { "" } else { "thought" });
            rb.signature = Some(OpaqueToken::new(protocol, "sig"));
            rb.redacted = redacted;
            ContentBlock::Reasoning(rb)
        };
        let mut req = ChatRequest::new(
            "m",
            vec![Message::new(
                Role::Assistant,
                vec![
                    signed("anthropic", false),
                    signed("bedrock", false),
                    signed("bedrock", true),
                    signed("gemini", false),
                    ContentBlock::Reasoning(ReasoningBlock::text("unsigned")),
                    ContentBlock::text("done"),
                ],
            )],
        );
        // An Anthropic client routed to Gemini: its own and Gemini's state stay.
        assert_eq!(drop_unroutable(&mut req, "anthropic", &["gemini"]), 2);
        assert_eq!(
            req.messages[0].content,
            vec![
                signed("anthropic", false),
                ContentBlock::Reasoning(ReasoningBlock::text("thought")),
                signed("gemini", false),
                ContentBlock::Reasoning(ReasoningBlock::text("unsigned")),
                ContentBlock::text("done"),
            ]
        );
    }
}
