//! Prompt routing hints. No model output or prompt text is kept here.
use crate::{EndpointEntry, catalog::Catalog, crypto::sha256, pii::PiiScanner};
use connectllm_core::{CacheControl, ChatRequest, ContentBlock, Role, WireProtocol};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Duration, Instant},
};

/// Controls generated hints. Explicit request settings always win.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CachePolicy {
    /// Do not add provider hints.
    Off,
    /// Allow routing keys for known supported deployments. No explicit writes.
    #[default]
    Auto,
    /// Also allow short billed breakpoints for repeated, economical prefixes.
    Repeated,
}

/// Automatic cache operation supported by a particular deployment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCache {
    /// Let the provider manage its own prefix cache.
    #[default]
    Implicit,
    /// Accept an explicit affinity key on the request.
    Key,
    /// Accept a five-minute breakpoint on system text.
    Breakpoint,
}

/// Only use an unambiguous, stable leading system instruction. Avoid signed
/// histories and stateful continuations. A 4 KiB threshold is a heuristic.
pub(crate) fn prefix(req: &ChatRequest) -> Option<[u8; 32]> {
    if req.previous_response_id.is_some()
        || req.prompt_cache_retention.is_some()
        || !req.extra_params.is_empty()
        || !req.tools.is_empty()
        || !req.mcp_servers.is_empty()
        || req.messages.len() != 2
        || req.messages[0].role != Role::System
        || req.messages[1].role != Role::User
        || !req.messages.iter().all(|m| {
            matches!(
                m.content.as_slice(),
                [ContentBlock::Text {
                    cache_control: None,
                    ..
                }]
            )
        })
    {
        return None;
    }
    let ContentBlock::Text { text, .. } = &req.messages[0].content[0] else {
        return None;
    };
    if text.len() < 4096 || !PiiScanner::scan_request(req).is_empty() {
        return None;
    }
    Some(sha256(text.as_bytes()))
}

#[derive(Default)]
pub(crate) struct PrefixHistory(Mutex<HashMap<[u8; 32], Instant>>);

impl PrefixHistory {
    pub(crate) fn prepare(
        &self,
        policy: CachePolicy,
        catalog: &Catalog,
        ep: &EndpointEntry,
        req: &mut ChatRequest,
    ) {
        if ep.zdr
            || policy == CachePolicy::Off
            || ep.prompt_cache == PromptCache::Implicit
            || ep
                .declared_models
                .get(&req.model)
                .is_some_and(|m| m.prompt_caching == connectllm_core::CapabilityLevel::Unsupported)
            || req.cache_affinity_key.is_some()
        {
            return;
        }
        let Some(key) = prefix(req) else { return };
        let Some(price) = catalog.billable_price(&req.model) else {
            return;
        };
        let Some(read) = price
            .cache_read_micros_per_1m
            .filter(|r| *r < price.input_micros_per_1m)
        else {
            return;
        };
        match ep.prompt_cache {
            PromptCache::Key => {
                #[cfg(feature = "openai")]
                if matches!(
                    ep.protocol,
                    WireProtocol::OpenAiChat | WireProtocol::OpenResponses
                ) && !crate::protocols::openai_chat::predates_prompt_cache_options(&req.model)
                    && req.model.starts_with("gpt-")
                {
                    return;
                }
                use base64::Engine;
                req.cache_affinity_key =
                    Some(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(key));
            }
            PromptCache::Breakpoint if policy == CachePolicy::Repeated => {
                if !matches!(
                    ep.protocol,
                    WireProtocol::AnthropicMessages
                        | WireProtocol::BedrockConverse
                        | WireProtocol::BedrockInvoke
                        | WireProtocol::Custom
                ) {
                    return;
                }
                // Require savings at the base rates with one further read.
                let Some(write) = price.cache_write_5m_micros_per_1m else {
                    return;
                };
                if u128::from(write) + u128::from(read) >= 2 * u128::from(price.input_micros_per_1m)
                {
                    return;
                }
                let id = sha256(
                    &serde_json::to_vec(&(&ep.id, &req.model, key)).expect("serializable prefix"),
                );
                let mut history = self.0.lock().unwrap_or_else(|e| e.into_inner());
                let now = Instant::now();
                if history.len() >= 4096 && !history.contains_key(&id) {
                    history.retain(|_, at| at.elapsed() < Duration::from_secs(300));
                    if history.len() >= 4096 {
                        return;
                    }
                }
                if history
                    .insert(id, now)
                    .is_some_and(|at| at.elapsed() < Duration::from_secs(300))
                    && let ContentBlock::Text { cache_control, .. } =
                        &mut req.messages[0].content[0]
                {
                    *cache_control = Some(CacheControl::ephemeral_5m());
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use connectllm_core::Message;
    #[test]
    fn auto_keys_respect_existing_preferences_and_privacy() {
        let catalog = Catalog::builtin();
        let mut ep = EndpointEntry::new("a", WireProtocol::OpenAiChat);
        ep.prompt_cache = PromptCache::Key;
        let history = PrefixHistory::default();
        let request = ChatRequest::new(
            "gpt-5.4-mini",
            vec![Message::system("prefix ".repeat(800)), Message::user("hi")],
        );
        let mut repeated = request.clone();
        history.prepare(CachePolicy::Auto, &catalog, &ep, &mut repeated);
        assert!(repeated.cache_affinity_key.is_some());
        let mut custom = request.clone().with_cache_affinity("chosen");
        history.prepare(CachePolicy::Auto, &catalog, &ep, &mut custom);
        assert_eq!(custom.cache_affinity_key.as_deref(), Some("chosen"));
        let mut private = request.clone();
        private.messages[1] = Message::user("My SSN is 123-45-6789");
        history.prepare(CachePolicy::Auto, &catalog, &ep, &mut private);
        assert!(private.cache_affinity_key.is_none());
        let mut off = request.clone();
        history.prepare(CachePolicy::Off, &catalog, &ep, &mut off);
        assert_eq!(off, request);
    }

    #[test]
    fn explicit_writes_need_repeat_permission_and_savings() {
        let history = PrefixHistory::default();
        let catalog = Catalog::builtin();
        let mut entry = EndpointEntry::new("a", WireProtocol::AnthropicMessages);
        entry.prompt_cache = PromptCache::Breakpoint;
        let req = ChatRequest::new(
            "claude-opus-4-8",
            vec![Message::system("example ".repeat(800)), Message::user("hi")],
        );
        let mut r = req.clone();
        for p in [CachePolicy::Auto, CachePolicy::Repeated] {
            history.prepare(p, &catalog, &entry, &mut r);
            assert_eq!(r, req);
        }
        history.prepare(CachePolicy::Repeated, &catalog, &entry, &mut r);
        assert!(matches!(
            &r.messages[0].content[0],
            ContentBlock::Text {
                cache_control: Some(_),
                ..
            }
        ));
        entry.zdr = true;
        let mut private = req.clone();
        history.prepare(CachePolicy::Repeated, &catalog, &entry, &mut private);
        assert_eq!(private, req);
    }
}
