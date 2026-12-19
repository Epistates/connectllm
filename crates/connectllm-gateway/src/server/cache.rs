//! Exact response reuse after authentication, placement and input validation.
#[cfg(feature = "redis-cache")]
mod shared;
use super::{GatewayState, Route, VirtualKeyConfig};
use crate::{
    GatewayError, ResponseCacheConfig, Reuse,
    auth::sha256_hex,
    metering::{Meter, Outcome, now_ms, price_for},
};
use bytes::Bytes;
use connectllm_core::{RoutingPolicy, Usage};
use connectllm_engine::pii::PiiScanner;
use http::HeaderMap;
use serde_json::Value;
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

const MAX_BYTES: usize = 64 * 1024;
const MAX_ENTRIES: usize = 4096;

#[derive(Clone)]
struct Item {
    body: Bytes,
    cost: u64,
    latency: u64,
}
#[derive(Default)]
struct Memory {
    entries: VecDeque<(Instant, String, Item)>,
    bytes: usize,
}
type SemanticKey = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;
type Disk = Arc<Mutex<rusqlite::Connection>>;
#[derive(Default)]
pub(super) struct Cache {
    config: ResponseCacheConfig,
    memory: Mutex<Memory>,
    disk: Option<Disk>,
    #[cfg(feature = "redis-cache")]
    shared: Option<shared::RedisStore>,
    semantic: Option<SemanticKey>,
    locks: Mutex<HashMap<String, Weak<AsyncMutex<()>>>>,
    hit: AtomicU64,
    miss: AtomicU64,
    bypass: AtomicU64,
    waited: AtomicU64,
    evicted: AtomicU64,
    avoided: AtomicU64,
    latency: AtomicU64,
    errors: AtomicU64,
}

/// Dropping a cancelled or failed leader unblocks the next waiter without publishing.
pub(super) struct Access {
    id: String,
    _guard: OwnedMutexGuard<()>,
    start: Instant,
    hit: Option<Item>,
}

impl Access {
    pub(super) fn body(&self) -> Option<Bytes> {
        self.hit.as_ref().map(|i| i.body.clone())
    }

    pub(super) async fn settle_hit(
        &self,
        state: &GatewayState,
        mut meter: Meter,
        endpoint: String,
    ) -> Result<(), GatewayError> {
        meter.dispatched().await?;
        meter
            .settle(Outcome {
                endpoint,
                cost: Some(0),
                status: 200,
                cache_hit: true,
                ..Default::default()
            })
            .await?;
        if let Some(item) = &self.hit {
            state.responses.hit.fetch_add(1, Relaxed);
            state.responses.avoided.fetch_add(item.cost, Relaxed);
            state.responses.latency.fetch_add(item.latency, Relaxed);
        }
        Ok(())
    }

    pub(super) async fn store(
        self,
        state: &GatewayState,
        route: &Route,
        body: Bytes,
        usage: &Usage,
    ) {
        if body.len() > MAX_BYTES {
            return;
        }
        let Ok(value) = serde_json::from_slice::<Value>(&body) else {
            return;
        };
        if !PiiScanner::scan_json(&value).is_empty() {
            return;
        }
        let cost = if route.all_free {
            0
        } else {
            usage
                .cost_microdollars
                .or_else(|| {
                    price_for(state, &route.effective_model)
                        .map(|p| usage.estimate_cost_microdollars(&p))
                })
                .unwrap_or(0)
        };
        let item = Item {
            body,
            cost,
            latency: self.start.elapsed().as_millis() as u64,
        };
        state.responses.write(self.id, item).await;
    }
}

impl GatewayState {
    /// After configuring the memory cache, opt in to application-defined equivalence.
    /// Equal keys permit replay. Return None for unknown inputs. The callback must
    /// be fast, deterministic and local. Callers must request semantic reuse explicitly.
    pub fn set_semantic_key(
        &mut self,
        key: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Result<(), String> {
        #[cfg(feature = "redis-cache")]
        if self.responses.shared.is_some() {
            return Err("semantic reuse needs a revisioned in-memory cache".into());
        }
        if self.responses.disk.is_some()
            || self.responses.config.mode == Reuse::Off
            || self.responses.config.revisions.is_empty()
        {
            return Err("semantic reuse needs a revisioned in-memory cache".into());
        }
        self.responses.semantic = Some(Box::new(key));
        Ok(())
    }

    /// Configure before sharing the gateway. Reconfiguring discards the memory cache.
    /// SQLite storage requires a private, dedicated file and a revision for each endpoint.
    pub fn configure_response_cache(&mut self, config: ResponseCacheConfig) -> Result<(), String> {
        config.validate()?;
        for endpoint in config.revisions.keys() {
            if !self.client.endpoints().contains_key(endpoint) {
                return Err(format!("unknown cache endpoint {endpoint}"));
            }
        }
        if let Some(path) = &config.sqlite_path {
            let mut opts = std::fs::OpenOptions::new();
            opts.create_new(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            if let Err(e) = opts.open(path)
                && e.kind() != std::io::ErrorKind::AlreadyExists
            {
                return Err(format!("cannot create response cache: {e}"));
            }
        }
        let disk = config
            .sqlite_path
            .as_ref()
            .map(|p| open_storage(p))
            .transpose()
            .map_err(|e| format!("cannot open response cache: {e}"))?;
        self.responses = Cache {
            #[cfg(feature = "redis-cache")]
            shared: config
                .redis
                .as_ref()
                .map(shared::RedisStore::from_env)
                .transpose()?,
            config,
            disk,
            ..Default::default()
        };
        Ok(())
    }
}

fn open_storage(path: &str) -> rusqlite::Result<Disk> {
    let db = rusqlite::Connection::open(path)?;
    let other: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name!='response_cache_v1')",
        [], |r| r.get(0),
    )?;
    if other {
        return Err(rusqlite::Error::InvalidQuery);
    }
    db.execute_batch("CREATE TABLE IF NOT EXISTS response_cache_v1(
        id TEXT PRIMARY KEY,expires INTEGER NOT NULL,body BLOB NOT NULL,cost INTEGER NOT NULL,latency INTEGER NOT NULL);")?;
    Ok(Arc::new(Mutex::new(db)))
}

pub(super) fn plain_response(v: &Value) -> bool {
    v["choices"].as_array().is_some_and(|choices| {
        choices.len() == 1 && {
            let choice = &choices[0];
            let m = &choice["message"];
            choice["finish_reason"] == "stop"
                && m["role"] == "assistant"
                && m["content"].is_string()
                && m.as_object().is_some_and(|obj| {
                    obj.iter()
                        .all(|(k, v)| matches!(k.as_str(), "role" | "content") || v.is_null())
                })
        }
    })
}

pub(super) fn plain_chat(raw: &Value) -> bool {
    raw.as_object().is_some_and(|obj| {
        obj.keys().all(|k| {
            matches!(
                k.as_str(),
                "model"
                    | "messages"
                    | "max_tokens"
                    | "max_completion_tokens"
                    | "temperature"
                    | "stream"
                    | "store"
            )
        })
    }) && raw["store"] == false
        && raw["temperature"].as_f64() == Some(0.)
        && raw["messages"].as_array().is_some_and(|a| {
            !a.is_empty()
                && a.iter().all(|m| {
                    m.as_object().is_some_and(|o| o.len() == 2)
                        && matches!(m["role"].as_str(), Some("user" | "system"))
                        && m["content"].is_string()
                })
        })
}

impl Cache {
    pub(super) fn enabled(&self, state: &GatewayState) -> bool {
        state.enable_response_cache || self.config.mode != Reuse::Off
    }

    fn identity(
        &self,
        state: &GatewayState,
        route: &Route,
        key: Option<&VirtualKeyConfig>,
        headers: &HeaderMap,
        operation: &str,
        body: &[u8],
    ) -> Option<String> {
        let key = key?;
        let endpoint = &route.endpoint_hint;
        let ep = state.client.endpoints().get(endpoint)?;
        let revision = self.config.revisions.get(endpoint);
        let explicit = headers.get("x-connectllm-cache");
        let semantic = explicit.is_some_and(|v| v == "semantic");
        if !self.enabled(state)
            || route.require_zdr
            || ep.zdr
            || body.len() > MAX_BYTES
            || headers.get_all("x-connectllm-cache").iter().count() > 1
            || (!semantic && explicit.is_some_and(|v| v != "allow"))
            || headers.contains_key("cache-control")
            || headers.contains_key("anthropic-beta")
            || headers.contains_key("anthropic-version")
            || (explicit.is_none() && self.config.mode != Reuse::Auto)
            || (revision.is_none()
                && (self.config.mode == Reuse::Auto
                    || self.disk.is_some()
                    || !self.config.revisions.is_empty()
                    || operation.ends_with("vector")))
            || !matches!(&route.ctx.routing, RoutingPolicy::Pinned { .. })
                && !matches!(&route.ctx.routing,RoutingPolicy::Smart{fallback_chain,..} if fallback_chain.len()==1)
        {
            return None;
        }
        let mut json: Value = serde_json::from_slice(body).ok()?;
        if !PiiScanner::scan_json(&json).is_empty() {
            return None;
        }
        let digest = if semantic {
            if operation != "translated"
                || json["messages"].as_array()?.len() != 1
                || json["messages"][0]["role"] != "user"
            {
                return None;
            }
            let class = self.semantic.as_ref()?(json["messages"][0]["content"].as_str()?)?;
            if class.trim().is_empty() || class.len() > MAX_BYTES {
                return None;
            }
            json["messages"][0]["content"] = Value::String(class);
            sha256_hex(&serde_json::to_vec(&json).ok()?)
        } else {
            sha256_hex(body)
        };
        let content_type = headers.get("content-type").map(|v| v.as_bytes());
        let scope = serde_json::to_vec(&(
            "v1",
            &key.id,
            &key.key_sha256,
            endpoint,
            ep.protocol,
            revision,
            operation,
            &route.effective_model,
            content_type,
            digest,
            semantic,
            self.config.ttl_seconds,
        ))
        .ok()?;
        Some(sha256_hex(&scope))
    }

    pub(super) async fn access(
        &self,
        state: &GatewayState,
        route: &Route,
        key: Option<&VirtualKeyConfig>,
        headers: &HeaderMap,
        operation: &str,
        body: Option<&[u8]>,
    ) -> Option<Access> {
        if !self.enabled(state) {
            return None;
        }
        let Some(id) = body.and_then(|b| self.identity(state, route, key, headers, operation, b))
        else {
            self.bypass.fetch_add(1, Relaxed);
            return None;
        };
        let lock = {
            let mut locks = self.locks.lock().ok()?;
            if locks.len() >= MAX_ENTRIES {
                locks.retain(|_, v| v.strong_count() > 0);
            }
            if let Some(lock) = locks.get(&id).and_then(Weak::upgrade) {
                self.waited.fetch_add(1, Relaxed);
                lock
            } else {
                if locks.len() >= MAX_ENTRIES {
                    return None;
                }
                let lock = Arc::new(AsyncMutex::new(()));
                locks.insert(id.clone(), Arc::downgrade(&lock));
                lock
            }
        };
        let guard = lock.lock_owned().await;
        let hit = self.read(&id).await;
        if hit.is_none() {
            self.miss.fetch_add(1, Relaxed);
        }
        Some(Access {
            id,
            _guard: guard,
            start: Instant::now(),
            hit,
        })
    }

    fn expire(&self, m: &mut Memory) {
        while m
            .entries
            .front()
            .is_some_and(|(at, _, _)| at.elapsed().as_secs() >= self.config.ttl_seconds)
        {
            self.pop(m);
        }
    }
    fn pop(&self, m: &mut Memory) {
        if let Some((_, _, old)) = m.entries.pop_front() {
            m.bytes -= old.body.len();
            self.evicted.fetch_add(1, Relaxed);
        }
    }
    async fn read(&self, id: &str) -> Option<Item> {
        #[cfg(feature = "redis-cache")]
        if let Some(redis) = &self.shared {
            return redis.read(id).await.unwrap_or_else(|_| {
                self.errors.fetch_add(1, Relaxed);
                None
            });
        }
        if let Some(db) = self.disk.clone() {
            let id = id.to_owned();
            let result = tokio::task::spawn_blocking(move || read_disk(db, id)).await;
            return match result {
                Ok(Ok(item)) => item,
                _ => {
                    self.errors.fetch_add(1, Relaxed);
                    None
                }
            };
        }
        let mut m = self.memory.lock().ok()?;
        self.expire(&mut m);
        m.entries
            .iter()
            .find(|(_, k, _)| k == id)
            .map(|(_, _, item)| item.clone())
    }
    async fn write(&self, id: String, item: Item) {
        #[cfg(feature = "redis-cache")]
        if let Some(redis) = &self.shared {
            if redis
                .write(&id, item, self.config.ttl_seconds)
                .await
                .is_err()
            {
                self.errors.fetch_add(1, Relaxed);
            }
            return;
        }
        let limit = self.config.max_memory_mb * 1024 * 1024;
        if let Some(db) = self.disk.clone() {
            let ttl = self.config.ttl_seconds * 1000;
            let result =
                tokio::task::spawn_blocking(move || write_disk(db, id, ttl, limit, item)).await;
            match result {
                Ok(Ok(count)) => {
                    self.evicted.fetch_add(count as u64, Relaxed);
                }
                _ => {
                    self.errors.fetch_add(1, Relaxed);
                }
            }
        } else if let Ok(mut m) = self.memory.lock() {
            self.expire(&mut m);
            while m.entries.len() >= MAX_ENTRIES || m.bytes + item.body.len() > limit {
                self.pop(&mut m);
            }
            m.bytes += item.body.len();
            m.entries.push_back((Instant::now(), id, item));
        }
    }

    pub(super) fn metrics(&self, output: &mut String) {
        use std::fmt::Write;
        for (label, value) in [
            ("hits", &self.hit),
            ("misses", &self.miss),
            ("bypasses", &self.bypass),
            ("waits", &self.waited),
            ("evictions", &self.evicted),
            ("estimated_saved_microdollars", &self.avoided),
            ("reused_origin_ms", &self.latency),
            ("storage_errors", &self.errors),
        ] {
            let _ = writeln!(
                output,
                "connectllm_response_cache_{label}_total {}",
                value.load(Relaxed)
            );
        }
    }
}

fn read_disk(db: Disk, id: String) -> rusqlite::Result<Option<Item>> {
    use rusqlite::OptionalExtension;
    let conn = db.lock().unwrap_or_else(|e| e.into_inner());
    conn.query_row(
        "SELECT body,cost,latency FROM response_cache_v1
         WHERE id=?1 AND expires>?2 AND length(body)<=?3",
        rusqlite::params![id, now_ms() as i64, MAX_BYTES as i64],
        |row| {
            Ok(Item {
                body: Bytes::from(row.get::<_, Vec<u8>>(0)?),
                cost: row.get::<_, i64>(1)?.max(0) as u64,
                latency: row.get::<_, i64>(2)?.max(0) as u64,
            })
        },
    )
    .optional()
}

fn write_disk(db: Disk, id: String, ttl: u64, limit: usize, item: Item) -> rusqlite::Result<usize> {
    let mut conn = db.lock().unwrap_or_else(|e| e.into_inner());
    let tx = conn.transaction()?;
    let now = now_ms();
    let expired = tx.execute(
        "DELETE FROM response_cache_v1 WHERE expires<=?1",
        [now as i64],
    )?;
    tx.execute(
        "INSERT OR REPLACE INTO response_cache_v1 VALUES (?1,?2,?3,?4,?5)",
        rusqlite::params![
            id,
            (now + ttl) as i64,
            item.body.as_ref(),
            i64::try_from(item.cost).unwrap_or(i64::MAX),
            item.latency as i64
        ],
    )?;
    let victims = tx.execute(
        "DELETE FROM response_cache_v1 WHERE rowid IN (
            SELECT rid FROM (
                SELECT rowid AS rid, row_number() OVER w AS n, sum(length(body)) OVER w AS size
                FROM response_cache_v1 WINDOW w AS (ORDER BY rowid DESC)
            ) WHERE n>?1 OR size>?2
        )",
        [MAX_ENTRIES as i64, limit as i64],
    )?;
    tx.commit()?;
    Ok(expired + victims)
}
