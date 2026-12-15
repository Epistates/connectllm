use aws_lc_rs::digest;
use http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// One virtual API key and the policy the gateway enforces for requests made with it.
///
/// Read from the `virtual_keys` list of the gateway config. The plaintext key is never stored:
/// only its SHA-256, which [`VirtualKeyStore`] looks presented keys up by.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(deny_unknown_fields)]
pub struct VirtualKeyConfig {
    /// Stable name for the key. Rate windows, budgets, the audit ledger and error messages are
    /// keyed by it; it is not secret.
    pub id: String,
    /// Hex SHA-256 of the plaintext key (64 characters, either case).
    pub key_sha256: String,
    /// Endpoint ids the key may route to. Empty allows every endpoint.
    #[serde(default)]
    pub allowed_endpoints: Vec<String>,
    /// Model ids the key may request, matched against both the requested id and the base model
    /// of a virtual route. Empty allows every model. Listed models are also used as Prometheus
    /// labels instead of being folded into `other`.
    #[serde(default)]
    pub allowed_models: Vec<String>,
    /// Restricts the key to endpoints marked zero-data-retention.
    #[serde(default)]
    pub require_zdr: bool,
    /// Restricts the key to local endpoints.
    #[serde(default)]
    pub require_local: bool,
    /// Lifetime spending cap in microdollars (1e-6 USD), measured against the cost the audit
    /// ledger has recorded for this key. Each request reserves its estimated cost before
    /// dispatch and is refused with 429 when the reservation would exceed the cap. `None` means
    /// no cap.
    #[serde(default)]
    pub max_budget_microdollars: Option<u64>,
    /// Requests allowed per sliding 60-second window. `None` means no limit.
    #[serde(default)]
    pub rpm_limit: Option<u32>,
    /// Tokens allowed per sliding 60-second window. A request reserves its input estimate plus
    /// its maximum output, capped at this limit, and the reservation is replaced with the actual
    /// usage when it completes. A request whose input estimate alone exceeds the limit is
    /// refused with 400. `None` means no limit.
    #[serde(default)]
    pub tpm_limit: Option<u64>,
    /// Metered calls (chat, embeddings, rerank, token counts) the key may have in flight at
    /// once, streams included until they end; more get 429 with `Retry-After: 1`. Applies on
    /// top of the gateway-wide `max_concurrent_requests`. `None` means no per-key limit.
    #[serde(default)]
    pub max_concurrent: Option<u32>,
    /// Grants access to `/metrics` and `/v1/admin/ledger` when authentication is required.
    #[serde(default)]
    pub is_admin: bool,
    /// Rejects the key as if it did not exist, without removing it from the config.
    #[serde(default)]
    pub disabled: bool,
}

impl VirtualKeyConfig {
    /// Builds a key entry from a plaintext key, storing only its SHA-256. Intended for tests and
    /// embedding; production keys come from `connectllm keygen` (32 random bytes).
    pub fn from_plaintext(id: impl Into<String>, plaintext_key: &str) -> Self {
        Self {
            id: id.into(),
            key_sha256: sha256_hex(plaintext_key.as_bytes()),
            allowed_endpoints: Vec::new(),
            allowed_models: Vec::new(),
            require_zdr: false,
            require_local: false,
            max_budget_microdollars: None,
            rpm_limit: None,
            tpm_limit: None,
            max_concurrent: None,
            is_admin: false,
            disabled: false,
        }
    }
}

/// Length of the sliding RPM and TPM windows.
const RATE_WINDOW: Duration = Duration::from_secs(60);

#[derive(Default)]
struct RateWindow {
    requests: VecDeque<Instant>,
    tokens: VecDeque<(Instant, u64)>,
    charges: HashMap<u64, u64>,
    used: u128,
}

/// Why a request was refused by a key's RPM or TPM window, and when the window can admit it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RateRejection {
    pub message: String,
    /// Time until enough of the window expires for the request to fit, rounded up to whole
    /// seconds and at least one second.
    pub retry_after_secs: u64,
}

/// Identifies the TPM estimate recorded by [`VirtualKeyStore::check_and_record_rate`], so that
/// [`VirtualKeyStore::settle_tokens`] can replace it with the actual token count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RateTicket(u64);

/// Virtual key store with sliding-window RPM/TPM limits.
///
/// Keys are 256-bit random secrets (see `connectllm keygen`). The store keeps only the SHA-256 of
/// each key and looks a presented key up by its hash. No salt or constant-time comparison is
/// needed: the hash of a high-entropy key reveals nothing useful and cannot be brute-forced, and
/// a lookup by hash does not compare secret bytes.
pub struct VirtualKeyStore {
    by_hash: HashMap<String, VirtualKeyConfig>,
    windows: HashMap<String, Mutex<RateWindow>>,
    /// Per-key in-flight limits, for keys with `max_concurrent`.
    in_flight: HashMap<String, Arc<Semaphore>>,
    next_ticket: AtomicU64,
}

impl Default for VirtualKeyStore {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl VirtualKeyStore {
    /// Builds a store from key entries, indexing each by its lowercased `key_sha256`. When two
    /// entries share a hash, the later one wins.
    pub fn new(keys: Vec<VirtualKeyConfig>) -> Self {
        let mut by_hash = HashMap::with_capacity(keys.len());
        for k in keys {
            by_hash.insert(k.key_sha256.to_ascii_lowercase(), k);
        }
        Self {
            windows: by_hash
                .values()
                .map(|k| (k.id.clone(), Mutex::default()))
                .collect(),
            in_flight: by_hash
                .values()
                .filter_map(|k| {
                    let limit = k.max_concurrent?;
                    Some((k.id.clone(), Arc::new(Semaphore::new(limit as usize))))
                })
                .collect(),
            by_hash,
            next_ticket: AtomicU64::new(1),
        }
    }

    /// True when the store holds no keys. The gateway then runs without authentication unless
    /// its config says otherwise.
    pub fn is_empty(&self) -> bool {
        self.by_hash.is_empty()
    }

    pub(crate) fn has_enabled_key(&self) -> bool {
        self.by_hash.values().any(|key| !key.disabled)
    }

    pub(crate) fn extract_raw_key(headers: &HeaderMap) -> Option<String> {
        if let Some(auth) = headers
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        {
            let trimmed = auth.trim();
            if let Some(tok) = trimmed
                .strip_prefix("Bearer ")
                .or_else(|| trimmed.strip_prefix("bearer "))
            {
                let t = tok.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        for hdr in ["x-api-key", "x-goog-api-key"] {
            if let Some(v) = headers.get(hdr).and_then(|val| val.to_str().ok()) {
                let t = v.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        None
    }

    /// Finds the key presented in `headers`, or `None` when no key is presented, it is
    /// unknown, or it is disabled.
    ///
    /// The key is read from `Authorization: Bearer <key>`, then `x-api-key`, then
    /// `x-goog-api-key`, so clients of the OpenAI, Anthropic and Gemini dialects can each use
    /// their own header.
    pub fn authenticate(&self, headers: &HeaderMap) -> Option<&VirtualKeyConfig> {
        let raw = Self::extract_raw_key(headers)?;
        let hash = sha256_hex(raw.as_bytes());
        let cfg = self.by_hash.get(&hash)?;
        if cfg.disabled {
            return None;
        }
        Some(cfg)
    }

    /// Checks the RPM and TPM limits and, when both pass, records the request and its token
    /// estimate in one step under one lock. Settle the returned ticket with the actual count.
    pub(crate) fn check_and_record_rate(
        &self,
        key: &VirtualKeyConfig,
        estimated_tokens: u64,
    ) -> Result<RateTicket, RateRejection> {
        if key.rpm_limit.is_none() && key.tpm_limit.is_none() {
            return Ok(RateTicket(0));
        }
        let mut win = self
            .windows
            .get(&key.id)
            .ok_or_else(|| RateRejection {
                message: "unknown key".into(),
                retry_after_secs: 1,
            })?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let expired = |t: &Instant| now.duration_since(*t) >= RATE_WINDOW;
        // Seconds until an entry recorded at `t` leaves the window.
        let frees_in = |t: Instant| {
            let left = RATE_WINDOW.saturating_sub(now.duration_since(t));
            left.as_secs() + u64::from(left.subsec_nanos() > 0)
        };
        while win.requests.front().is_some_and(expired) {
            win.requests.pop_front();
        }
        while win.tokens.front().is_some_and(|(t, _)| expired(t)) {
            if let Some((_, id)) = win.tokens.pop_front() {
                let amount = win.charges.remove(&id).unwrap_or_default();
                win.used -= u128::from(amount);
            }
        }
        if let Some(rpm) = key.rpm_limit
            && win.requests.len() as u32 >= rpm
        {
            // The request fits once all but `rpm - 1` of the recorded requests have expired.
            let blocking = win.requests.len() - rpm as usize;
            let at = win.requests.get(blocking).copied().unwrap_or(now);
            return Err(RateRejection {
                message: format!("virtual key `{}` exceeded RPM limit ({rpm})", key.id),
                retry_after_secs: frees_in(at).max(1),
            });
        }
        if let Some(tpm) = key.tpm_limit
            && win.used + u128::from(estimated_tokens) > u128::from(tpm)
        {
            // Walk the window oldest first until enough tokens would have expired.
            let need = win.used + u128::from(estimated_tokens) - u128::from(tpm);
            let mut freed = 0u128;
            let mut wait = RATE_WINDOW.as_secs();
            for (t, id) in &win.tokens {
                freed += u128::from(win.charges.get(id).copied().unwrap_or_default());
                if freed >= need {
                    wait = frees_in(*t);
                    break;
                }
            }
            return Err(RateRejection {
                message: format!(
                    "virtual key `{}` exceeded TPM limit ({tpm}): {} tokens in the last minute and {estimated_tokens} reserved for this request",
                    key.id, win.used
                ),
                retry_after_secs: wait.max(1),
            });
        }

        if key.rpm_limit.is_some() {
            win.requests.push_back(now);
        }
        if key.tpm_limit.is_none() {
            return Ok(RateTicket(0));
        }
        let ticket = RateTicket(self.next_ticket.fetch_add(1, Ordering::Relaxed));
        win.tokens.push_back((now, ticket.0));
        win.charges.insert(ticket.0, estimated_tokens);
        win.used += u128::from(estimated_tokens);
        Ok(ticket)
    }

    /// Takes one of the key's `max_concurrent` slots, held until the permit is dropped.
    /// `Ok(None)` when the key has no per-key limit.
    pub(crate) fn try_begin_call(
        &self,
        key: &VirtualKeyConfig,
    ) -> Result<Option<OwnedSemaphorePermit>, RateRejection> {
        let Some(slots) = self.in_flight.get(&key.id) else {
            return Ok(None);
        };
        slots
            .clone()
            .try_acquire_owned()
            .map(Some)
            .map_err(|_| RateRejection {
                message: format!(
                    "virtual key `{}` already has {} calls in flight (max_concurrent)",
                    key.id,
                    key.max_concurrent.unwrap_or_default()
                ),
                retry_after_secs: 1,
            })
    }

    /// Replaces the estimate recorded under `ticket` with the actual token count.
    pub(crate) fn settle_tokens(&self, key_id: &str, ticket: RateTicket, actual_tokens: u64) {
        if ticket.0 == 0 {
            return;
        }
        let Some(window) = self.windows.get(key_id) else {
            return;
        };
        let mut win = window.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = win.charges.get_mut(&ticket.0) {
            let old = std::mem::replace(slot, actual_tokens);
            win.used = win.used - u128::from(old) + u128::from(actual_tokens);
        }
    }
}

/// True when `s` is a lowercase or uppercase hex SHA-256 digest (64 hex characters).
pub(crate) fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Lowercase hex encoding.
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Lowercase hex SHA-256 of `data`: the form virtual keys and the metrics token are stored in.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    hex_encode(digest::digest(&digest::SHA256, data).as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn late_settlement_does_not_change_the_next_window() {
        let mut key = VirtualKeyConfig::from_plaintext("a", "a");
        key.tpm_limit = Some(10);
        let store = VirtualKeyStore::new(vec![key.clone()]);
        let ticket = store.check_and_record_rate(&key, 10).unwrap();
        let mut window = store.windows[&key.id].lock().unwrap();
        window.tokens.front_mut().unwrap().0 = Instant::now() - Duration::from_secs(61);
        drop(window);
        let current = store.check_and_record_rate(&key, 9).unwrap();
        store.settle_tokens(&key.id, ticket, u64::MAX);
        assert!(store.check_and_record_rate(&key, 1).is_ok());
        assert!(store.check_and_record_rate(&key, 1).is_err());
        store.settle_tokens(&key.id, current, 1);
        assert!(store.check_and_record_rate(&key, 8).is_ok());
    }

    #[test]
    fn rejections_say_when_the_window_frees() {
        let mut key = VirtualKeyConfig::from_plaintext("a", "a");
        key.rpm_limit = Some(1);
        let store = VirtualKeyStore::new(vec![key.clone()]);
        store.check_and_record_rate(&key, 0).unwrap();
        let rejected = store.check_and_record_rate(&key, 0).unwrap_err();
        assert!(
            (59..=60).contains(&rejected.retry_after_secs),
            "{rejected:?}"
        );

        key.rpm_limit = None;
        key.tpm_limit = Some(10);
        let store = VirtualKeyStore::new(vec![key.clone()]);
        let old = store.check_and_record_rate(&key, 6).unwrap();
        let mut window = store.windows[&key.id].lock().unwrap();
        window.tokens.front_mut().unwrap().0 = Instant::now() - Duration::from_secs(50);
        drop(window);
        store.check_and_record_rate(&key, 4).unwrap();
        // Freeing the 6 older tokens (10 seconds from now) is enough for a 5-token request.
        let rejected = store.check_and_record_rate(&key, 5).unwrap_err();
        assert!(
            (9..=10).contains(&rejected.retry_after_secs),
            "{rejected:?}"
        );
        store.settle_tokens(&key.id, old, 6);
    }
}
