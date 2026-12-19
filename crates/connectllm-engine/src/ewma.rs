//! Per-route latency and health tracking for smart routing, and virtual route names.
//!
//! [`EwmaTracker`] keeps an exponentially weighted moving average of time to first token,
//! output speed, error rate and cache hit rate for each `(endpoint, model)` pair. The client
//! records every chat call in it and ranks candidates by [`EwmaTracker::latency_score`] under
//! the `Fastest` strategy and as the tie-break under `Cheapest`. State can be saved to and
//! loaded from a JSON file so routing keeps its history across restarts.
//!
//! [`parse_virtual_route`] reads the routing names a request's model may carry: `route:*`
//! strategies and `:nitro`, `:floor`, `:local` and `:zdr` suffixes.

use connectllm_core::{ErrorDisposition, LlmError, SmartStrategy};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
const MAX_AGE: Duration = Duration::from_secs(900);
const MAX_ROUTES: usize = 4096;
/// Each route's last update, its averages, and whether its latency and speed come from a real
/// success rather than the placeholders an error-only route starts with.
type History = HashMap<(String, String), (Instant, RouteMetrics, bool)>;
use tokio::io::AsyncWriteExt;
use tokio::sync::RwLock;

static EWMA_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// A route key that can be borrowed, so lookups on the hot path allocate nothing: the map
/// owns `(String, String)` keys and is queried with `(&str, &str)` pairs.
trait RouteKey {
    fn parts(&self) -> (&str, &str);
}

impl RouteKey for (String, String) {
    fn parts(&self) -> (&str, &str) {
        (&self.0, &self.1)
    }
}

impl RouteKey for (&str, &str) {
    fn parts(&self) -> (&str, &str) {
        *self
    }
}

impl<'a> std::borrow::Borrow<dyn RouteKey + 'a> for (String, String) {
    fn borrow(&self) -> &(dyn RouteKey + 'a) {
        self
    }
}

// Hashes exactly like the owned tuple: each `str` in order.
impl std::hash::Hash for dyn RouteKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (endpoint, model) = self.parts();
        endpoint.hash(state);
        model.hash(state);
    }
}

impl PartialEq for dyn RouteKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn RouteKey + '_ {}

impl RouteMetrics {
    fn is_finite(&self) -> bool {
        self.ewma_ttft_ms.is_finite()
            && self.ewma_tps.is_finite()
            && self.ewma_error_rate.is_finite()
            && self.ewma_cache_hit_rate.is_finite()
    }
}

/// The moving averages for one `(endpoint, model)` route. Field names are the on-disk
/// snapshot format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteMetrics {
    /// Time to first token, in milliseconds (total latency for calls that report none).
    pub ewma_ttft_ms: f64,
    /// Output speed, in output tokens per second of total latency.
    pub ewma_tps: f64,
    /// Share of recorded calls that failed, from 0.0 to 1.0.
    pub ewma_error_rate: f64,
    /// Share of input tokens served from the provider's prompt cache, from 0.0 to 1.0.
    pub ewma_cache_hit_rate: f64,
    /// Number of successes and failures recorded.
    pub samples: u64,
}

/// One route in an [`EwmaSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EwmaSnapshotEntry {
    /// Endpoint id.
    pub endpoint: String,
    /// Model id.
    pub model: String,
    /// The route's averages.
    pub metrics: RouteMetrics,
}

/// A serializable copy of an [`EwmaTracker`]'s state, as written by
/// [`EwmaTracker::save_to_path`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EwmaSnapshot {
    /// Format version. Only version 1 can be merged.
    pub schema_version: u32,
    /// Every route with finite averages, sorted by endpoint, then model.
    pub entries: Vec<EwmaSnapshotEntry>,
}

/// Exponentially weighted moving averages of latency, speed, errors and cache hits per
/// `(endpoint, model)` route. Safe to share between tasks and clients.
///
/// Each new sample moves an average by `alpha` times the difference: a higher alpha follows
/// recent calls more closely. The state is in memory; persist it with
/// [`save_to_path`](Self::save_to_path) and [`load_from_path`](Self::load_from_path).
pub struct EwmaTracker {
    alpha: f64,
    state: RwLock<History>,
    decisions: AtomicU64,
}

impl Default for EwmaTracker {
    fn default() -> Self {
        Self::new(Self::DEFAULT_ALPHA)
    }
}

impl EwmaTracker {
    /// Smoothing factor used when `new` is given a non-finite alpha.
    pub const DEFAULT_ALPHA: f64 = 0.3;

    /// Creates a tracker. `alpha` is clamped to `0.05..=0.95`; a NaN or infinite alpha is
    /// replaced by [`Self::DEFAULT_ALPHA`], because it would poison every average it touched.
    pub fn new(alpha: f64) -> Self {
        let alpha = if alpha.is_finite() {
            alpha
        } else {
            Self::DEFAULT_ALPHA
        };
        Self {
            alpha: alpha.clamp(0.05, 0.95),
            state: RwLock::new(HashMap::new()),
            decisions: AtomicU64::new(0),
        }
    }

    /// Occasionally try an eligible route lacking a recent sample. No synthetic traffic.
    pub(crate) fn probe_due(&self) -> bool {
        self.decisions.fetch_add(1, Ordering::Relaxed) % 32 == 31
    }

    /// Reclaim the oldest quarter in one pass to amortize admission at capacity.
    fn admit(guard: &mut History, key: &dyn RouteKey) {
        if guard
            .get(key)
            .is_some_and(|(at, ..)| at.elapsed() >= MAX_AGE)
        {
            guard.remove(key);
        }
        if guard.len() >= MAX_ROUTES && !guard.contains_key(key) {
            let mut ages = guard.values().map(|(at, ..)| *at).collect::<Vec<_>>();
            let cutoff = *ages.select_nth_unstable(MAX_ROUTES / 4).1;
            guard.retain(|_, (at, ..)| *at > cutoff);
        }
    }

    /// Records `err` against the route only when it says something about the endpoint's health:
    /// rate limits, transient failures and local saturation (`RetryAfter` and `FailoverAllowed`
    /// dispositions). The caller's own mistakes (invalid request, context overflow, content
    /// filter, unsupported capability) and cancellations are ignored. Returns whether it counted.
    pub async fn record_failure(&self, endpoint: &str, model: &str, err: &LlmError) -> bool {
        let counts = matches!(
            err.disposition(),
            ErrorDisposition::RetryAfter(_) | ErrorDisposition::FailoverAllowed
        );
        if counts {
            self.record_error(endpoint, model).await;
        }
        counts
    }

    /// Records a successful call: time to first token (`ttft_ms`, or `total_latency_ms` when
    /// `None`), output tokens over total latency as speed, and `cached_input_tokens` over
    /// `input_tokens` as cache hit rate. All times are in milliseconds. It also decays the
    /// route's error rate. The first success sets the latency, speed and cache averages
    /// directly, even after errors were recorded for the route.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_success(
        &self,
        endpoint: &str,
        model: &str,
        ttft_ms: Option<u64>,
        output_tokens: u64,
        total_latency_ms: u64,
        cached_input_tokens: u64,
        input_tokens: u64,
    ) {
        let ttft = ttft_ms.unwrap_or(total_latency_ms) as f64;
        let secs = (total_latency_ms.max(1) as f64) / 1000.0;
        let tps = (output_tokens as f64) / secs;
        let cache_hit = if input_tokens > 0 {
            (cached_input_tokens as f64 / input_tokens as f64).min(1.0)
        } else {
            0.0
        };

        if model.len() > 512 || endpoint.len() > 128 {
            return;
        }
        let mut guard = self.state.write().await;
        let key: &dyn RouteKey = &(endpoint, model);
        Self::admit(&mut guard, key);
        match guard.get_mut(key) {
            Some((at, m, measured)) => {
                *at = Instant::now();
                let a = self.alpha;
                if *measured {
                    m.ewma_ttft_ms = a * ttft + (1.0 - a) * m.ewma_ttft_ms;
                    m.ewma_tps = a * tps + (1.0 - a) * m.ewma_tps;
                    m.ewma_cache_hit_rate = a * cache_hit + (1.0 - a) * m.ewma_cache_hit_rate;
                } else {
                    // The first success after errors replaces the placeholders outright.
                    m.ewma_ttft_ms = ttft;
                    m.ewma_tps = tps;
                    m.ewma_cache_hit_rate = cache_hit;
                    *measured = true;
                }
                m.ewma_error_rate *= 1.0 - a;
                m.samples = m.samples.saturating_add(1);
            }
            None => {
                guard.insert(
                    (endpoint.to_string(), model.to_string()),
                    (
                        Instant::now(),
                        RouteMetrics {
                            ewma_ttft_ms: ttft,
                            ewma_tps: tps,
                            ewma_error_rate: 0.0,
                            ewma_cache_hit_rate: cache_hit,
                            samples: 1,
                        },
                        true,
                    ),
                );
            }
        }
    }

    /// Records a failure unconditionally. Routing code should prefer [`Self::record_failure`],
    /// which ignores errors that are not the endpoint's fault.
    pub async fn record_error(&self, endpoint: &str, model: &str) {
        if model.len() > 512 || endpoint.len() > 128 {
            return;
        }
        let mut guard = self.state.write().await;
        let key: &dyn RouteKey = &(endpoint, model);
        Self::admit(&mut guard, key);
        match guard.get_mut(key) {
            Some((at, m, _)) => {
                *at = Instant::now();
                let a = self.alpha;
                m.ewma_error_rate = a * 1.0 + (1.0 - a) * m.ewma_error_rate;
                m.samples = m.samples.saturating_add(1);
            }
            None => {
                guard.insert(
                    (endpoint.to_string(), model.to_string()),
                    (
                        Instant::now(),
                        RouteMetrics {
                            ewma_ttft_ms: 1_000.0,
                            ewma_tps: 10.0,
                            ewma_error_rate: 1.0,
                            ewma_cache_hit_rate: 0.0,
                            samples: 1,
                        },
                        false,
                    ),
                );
            }
        }
    }

    /// The route's current averages, or `None` if nothing has been recorded for it.
    pub async fn metrics(&self, endpoint: &str, model: &str) -> Option<RouteMetrics> {
        let guard = self.state.read().await;
        guard
            .get(&(endpoint, model) as &dyn RouteKey)
            .filter(|(at, ..)| at.elapsed() < MAX_AGE)
            .map(|(_, m, _)| m.clone())
    }

    /// A ranking score for the route; lower is faster and healthier. It is time to first token
    /// in milliseconds, plus 50 000 divided by tokens per second (floored at 1), plus 10 000
    /// times the error rate. A route with no history scores `f64::INFINITY`, so it ranks after
    /// every measured route instead of looking fastest.
    pub async fn latency_score(&self, endpoint: &str, model: &str) -> f64 {
        let guard = self.state.read().await;
        match guard
            .get(&(endpoint, model) as &dyn RouteKey)
            .filter(|(at, ..)| at.elapsed() < MAX_AGE)
        {
            Some((_, m, _)) => {
                let score = m.ewma_ttft_ms
                    + (1000.0 / m.ewma_tps.max(1.0)) * 50.0
                    + m.ewma_error_rate * 10_000.0;
                if score.is_finite() {
                    score
                } else {
                    f64::INFINITY
                }
            }
            None => f64::INFINITY,
        }
    }

    /// A copy of every route whose averages are finite, sorted by endpoint and model.
    pub async fn snapshot(&self) -> EwmaSnapshot {
        let guard = self.state.read().await;
        let mut entries: Vec<EwmaSnapshotEntry> = guard
            .iter()
            .filter(|(_, (at, metrics, _))| at.elapsed() < MAX_AGE && metrics.is_finite())
            .map(|((endpoint, model), (_, metrics, _))| EwmaSnapshotEntry {
                endpoint: endpoint.clone(),
                model: model.clone(),
                metrics: metrics.clone(),
            })
            .collect();
        entries.sort_by(|a, b| {
            a.endpoint
                .cmp(&b.endpoint)
                .then_with(|| a.model.cmp(&b.model))
        });
        EwmaSnapshot {
            schema_version: 1,
            entries,
        }
    }

    /// Merges `snapshot` into the tracker: each route in it replaces the tracker's entry for
    /// that route, and routes not in it are kept. Entries with non-finite averages are skipped.
    pub async fn load_snapshot(&self, snapshot: EwmaSnapshot) {
        if snapshot.schema_version != 1 {
            return;
        }
        let mut guard = self.state.write().await;
        for entry in snapshot.entries {
            if guard.len() < MAX_ROUTES
                && entry.endpoint.len() <= 128
                && entry.model.len() <= 512
                && entry.metrics.is_finite()
            {
                guard.insert(
                    (entry.endpoint, entry.model),
                    // A snapshot does not record whether latency was measured; trust it.
                    (Instant::now(), entry.metrics, true),
                );
            }
        }
    }

    /// Writes a [`snapshot`](Self::snapshot) to `path` as pretty-printed JSON, creating parent
    /// directories. The file is replaced atomically: the JSON is written and synced to a
    /// temporary file beside it, which is then renamed over `path`.
    ///
    /// # Errors
    ///
    /// [`LlmError::Transient`] if a directory or file cannot be created, written or renamed.
    pub async fn save_to_path(&self, path: &Path) -> Result<(), LlmError> {
        let snap = self.snapshot().await;
        let json = serde_json::to_vec_pretty(&snap).map_err(|err| {
            LlmError::invalid_request(format!("failed serializing EWMA snapshot: {err}"))
        })?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            tokio::fs::create_dir_all(parent).await.map_err(|err| {
                LlmError::transient(format!(
                    "failed creating EWMA state dir `{}`: {err}",
                    parent.display()
                ))
            })?;
        }
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("ewma");
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = EWMA_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_file_name(format!(
            ".{file_name}.{}.{nonce}.{seq}.tmp",
            std::process::id()
        ));
        let write_err = |err: std::io::Error| {
            LlmError::transient(format!(
                "failed writing EWMA temp file `{}`: {err}",
                tmp_path.display()
            ))
        };
        let written = async {
            let mut file = tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .await?;
            file.write_all(&json).await?;
            file.sync_all().await
        }
        .await;
        if let Err(err) = written {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(write_err(err));
        }
        if let Err(err) = tokio::fs::rename(&tmp_path, path).await {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(LlmError::transient(format!(
                "failed renaming EWMA snapshot `{}`: {err}",
                path.display()
            )));
        }
        Ok(())
    }

    /// Loads a snapshot written by [`Self::save_to_path`]. Returns `Ok(false)` when the file does
    /// not exist. A corrupt file returns an error and leaves the tracker unchanged, so callers
    /// can log it and carry on with empty state.
    pub async fn load_from_path(&self, path: &Path) -> Result<bool, LlmError> {
        if let Ok(metadata) = tokio::fs::metadata(path).await {
            if metadata.len() > 16 * 1024 * 1024 {
                return Err(LlmError::invalid_request("EWMA snapshot too large"));
            }
            if metadata
                .modified()
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age >= MAX_AGE)
            {
                return Ok(false);
            }
        }
        match tokio::fs::read(path).await {
            Ok(bytes) => {
                let snap: EwmaSnapshot = serde_json::from_slice(&bytes).map_err(|err| {
                    LlmError::invalid_request(format!(
                        "invalid EWMA snapshot `{}`: {err}",
                        path.display()
                    ))
                })?;
                self.load_snapshot(snap).await;
                Ok(true)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(LlmError::transient(format!(
                "failed reading EWMA snapshot `{}`: {err}",
                path.display()
            ))),
        }
    }
}

/// The routing a request's model name asks for, as read by [`parse_virtual_route`]. Under
/// smart routing it overrides the context's strategy and adds to its ZDR and local
/// requirements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualRoute {
    /// How to order the candidate endpoints.
    pub strategy: SmartStrategy,
    /// Only zero-data-retention or local endpoints qualify.
    pub require_zdr: bool,
    /// Only local endpoints qualify.
    pub require_local: bool,
    /// The model before a suffix, or `None` for a bare `route:*` name, which needs a fallback
    /// chain in the call context to name the models.
    pub base_model: Option<String>,
}

/// Reads a routing name from a request's model, or returns `None` for an ordinary model id.
///
/// - `route:fastest`, `route:cheapest`, `route:estimated-cost`, `route:local-first` and `route:cache-sticky` pick
///   that strategy; `route:zdr` is local-first restricted to ZDR or local endpoints.
/// - `<model>:nitro` (fastest), `<model>:floor` (cheapest), `<model>:local` (local endpoints
///   only) and `<model>:zdr` (ZDR or local endpoints only) apply to `<model>`.
///
/// - `:ttft`, `:completion`, `:estimate` and `:sticky` select first-token time, completion
///   time, estimated request cost and cache affinity on a concrete model.
///
/// Only the last `:` is split on, so `qwen3:8b:local` routes `qwen3:8b`, while a model id
/// such as `qwen3:8b` with no known suffix is not a route.
pub fn parse_virtual_route(raw_model: &str) -> Option<VirtualRoute> {
    match raw_model {
        "route:fastest" => {
            return Some(VirtualRoute {
                strategy: SmartStrategy::Fastest,
                require_zdr: false,
                require_local: false,
                base_model: None,
            });
        }
        "route:estimated-cost" => {
            return Some(VirtualRoute {
                strategy: SmartStrategy::EstimatedCost,
                require_zdr: false,
                require_local: false,
                base_model: None,
            });
        }
        "route:cheapest" => {
            return Some(VirtualRoute {
                strategy: SmartStrategy::Cheapest,
                require_zdr: false,
                require_local: false,
                base_model: None,
            });
        }
        "route:local-first" => {
            return Some(VirtualRoute {
                strategy: SmartStrategy::LocalFirst,
                require_zdr: false,
                require_local: false,
                base_model: None,
            });
        }
        "route:zdr" => {
            return Some(VirtualRoute {
                strategy: SmartStrategy::LocalFirst,
                require_zdr: true,
                require_local: false,
                base_model: None,
            });
        }
        "route:cache-sticky" => {
            return Some(VirtualRoute {
                strategy: SmartStrategy::CacheSticky,
                require_zdr: false,
                require_local: false,
                base_model: None,
            });
        }
        _ => {}
    }

    if let Some((base, suffix)) = raw_model.rsplit_once(':') {
        if base.is_empty() {
            return None;
        }
        match suffix {
            "nitro" => {
                return Some(VirtualRoute {
                    strategy: SmartStrategy::Fastest,
                    require_zdr: false,
                    require_local: false,
                    base_model: Some(base.to_string()),
                });
            }
            "ttft" | "completion" | "sticky" => {
                return Some(VirtualRoute {
                    strategy: match suffix {
                        "ttft" => SmartStrategy::FirstToken,
                        "completion" => SmartStrategy::Completion,
                        _ => SmartStrategy::CacheSticky,
                    },
                    require_zdr: false,
                    require_local: false,
                    base_model: Some(base.to_string()),
                });
            }
            "estimate" => {
                return Some(VirtualRoute {
                    strategy: SmartStrategy::EstimatedCost,
                    require_zdr: false,
                    require_local: false,
                    base_model: Some(base.to_string()),
                });
            }
            "floor" => {
                return Some(VirtualRoute {
                    strategy: SmartStrategy::Cheapest,
                    require_zdr: false,
                    require_local: false,
                    base_model: Some(base.to_string()),
                });
            }
            "local" => {
                return Some(VirtualRoute {
                    strategy: SmartStrategy::LocalFirst,
                    require_zdr: false,
                    require_local: true,
                    base_model: Some(base.to_string()),
                });
            }
            "zdr" => {
                return Some(VirtualRoute {
                    strategy: SmartStrategy::LocalFirst,
                    require_zdr: true,
                    require_local: false,
                    base_model: Some(base.to_string()),
                });
            }
            _ => {}
        }
    }

    None
}

#[cfg(test)]
mod capacity_tests {
    use super::*;
    #[tokio::test]
    async fn unbounded_model_names_have_bounded_history() {
        let tracker = EwmaTracker::default();
        for i in 0..MAX_ROUTES * 2 {
            tracker.record_error("ep", &i.to_string()).await;
        }
        assert!(tracker.snapshot().await.entries.len() <= MAX_ROUTES);
        assert!(
            tracker
                .metrics("ep", &(MAX_ROUTES * 2 - 1).to_string())
                .await
                .is_some()
        );
    }

    #[tokio::test]
    async fn the_first_success_after_an_error_replaces_the_placeholders() {
        let tracker = EwmaTracker::new(0.5);
        tracker.record_error("ep", "m").await;
        tracker
            .record_success("ep", "m", Some(200), 500, 1_000, 50, 100)
            .await;
        let m = tracker.metrics("ep", "m").await.unwrap();
        assert_eq!(m.ewma_ttft_ms, 200.0);
        assert_eq!(m.ewma_tps, 500.0);
        assert_eq!(m.ewma_cache_hit_rate, 0.5);
        assert_eq!(m.ewma_error_rate, 0.5);
        assert_eq!(m.samples, 2);

        tracker
            .record_success("ep", "m", Some(400), 100, 1_000, 0, 100)
            .await;
        let m = tracker.metrics("ep", "m").await.unwrap();
        assert_eq!(m.ewma_ttft_ms, 300.0);
        assert_eq!(m.ewma_tps, 300.0);
        assert_eq!(m.ewma_cache_hit_rate, 0.25);
        tracker.record_error("ep", "m").await;
        assert_eq!(
            tracker.metrics("ep", "m").await.unwrap().ewma_ttft_ms,
            300.0
        );
    }

    #[tokio::test]
    async fn borrowed_lookups_find_owned_routes_and_keep_them_apart() {
        let tracker = EwmaTracker::default();
        tracker
            .record_success("ab", "c", Some(10), 10, 100, 0, 0)
            .await;
        tracker.record_error("a", "bc").await;
        assert_eq!(
            tracker.metrics("ab", "c").await.unwrap().ewma_error_rate,
            0.0
        );
        assert_eq!(
            tracker.metrics("a", "bc").await.unwrap().ewma_error_rate,
            1.0
        );
        assert!(tracker.metrics("abc", "").await.is_none());
        assert!(tracker.latency_score("ab", "c").await.is_finite());
        assert_eq!(tracker.snapshot().await.entries.len(), 2);
    }
}
