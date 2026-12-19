//! Deliberately narrow response reuse. Caller, operator and build must all opt in.
use super::{GatewayState, Route, VirtualKeyConfig};
use bytes::Bytes;
use connectllm_core::RoutingPolicy;
use connectllm_engine::pii::PiiScanner;
use serde_json::Value;
use std::{
    collections::VecDeque,
    sync::Mutex,
    time::{Duration, Instant},
};

const MAX_ENTRIES: usize = 128;
const MAX_BYTES: usize = 64 * 1024;
const TTL: Duration = Duration::from_secs(60);

#[derive(Default)]
pub(super) struct Cache(Mutex<VecDeque<(Instant, String, Bytes)>>);

pub(super) fn identity(
    state: &GatewayState,
    route: &Route,
    key: Option<&VirtualKeyConfig>,
    raw: &Value,
    body: &Bytes,
) -> Option<String> {
    let key = key?;
    let RoutingPolicy::Pinned { endpoint, .. } = &route.ctx.routing else {
        return None;
    };
    if !state.enable_response_cache
        || route.require_zdr
        || state.client.endpoints().get(endpoint)?.zdr
        || body.len() > MAX_BYTES
        || !PiiScanner::scan_json(raw).is_empty()
    {
        return None;
    }
    // Reject extensions, side effects, stored sessions and structured content by construction.
    if !raw.as_object()?.keys().all(|name| {
        matches!(
            name.as_str(),
            "model"
                | "messages"
                | "max_tokens"
                | "max_completion_tokens"
                | "temperature"
                | "stream"
                | "store"
        )
    }) || raw["store"] != false
        || raw["temperature"].as_f64() != Some(0.)
        || !raw["messages"].as_array()?.iter().all(|m| {
            m.as_object().is_some_and(|o| o.len() == 2)
                && matches!(m["role"].as_str(), Some("user" | "system"))
                && m["content"].is_string()
        })
    {
        return None;
    }
    let scope =
        serde_json::to_vec(&(&key.key_sha256, endpoint, crate::auth::sha256_hex(body))).ok()?;
    Some(crate::auth::sha256_hex(&scope))
}

impl Cache {
    pub(super) fn lookup(&self, id: &str) -> Option<Bytes> {
        let mut entries = self.0.lock().ok()?;
        entries.retain(|(at, _, _)| at.elapsed() < TTL);
        entries
            .iter()
            .find(|(_, k, _)| k == id)
            .map(|(_, _, body)| body.clone())
    }
    pub(super) fn put(&self, id: String, response: &Value) {
        if !PiiScanner::scan_json(response).is_empty() {
            return;
        }
        let Ok(body) = serde_json::to_vec(response) else {
            return;
        };
        if body.len() > MAX_BYTES {
            return;
        }
        if let Ok(mut entries) = self.0.lock() {
            entries.retain(|(at, k, _)| at.elapsed() < TTL && k != &id);
            if entries.len() >= MAX_ENTRIES {
                entries.pop_front();
            }
            entries.push_back((Instant::now(), id, Bytes::from(body)));
        }
    }
}
