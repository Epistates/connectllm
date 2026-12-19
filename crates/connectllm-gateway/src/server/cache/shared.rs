//! Single-endpoint shared storage. No connection work until the first eligible request.
use super::{Item, MAX_BYTES};
use crate::RedisCacheConfig;
use bytes::{Buf, BufMut, Bytes, BytesMut};
use fred::{prelude::*, types::ConnectHandle};
use std::{sync::OnceLock, time::Duration};
use tokio::time::timeout;

// Cost and original latency in big-endian u64s, then the original JSON bytes.
const HEADER: usize = 16;

pub(super) struct RedisStore {
    client: Client,
    driver: OnceLock<ConnectHandle>,
    namespace: String,
    deadline: Duration,
}

impl Drop for RedisStore {
    fn drop(&mut self) {
        if let Some(driver) = self.driver.get() {
            driver.abort();
        }
    }
}

fn connection(raw: &str) -> Result<Config, String> {
    // Keep URL and library errors out of diagnostic output.
    let invalid = "invalid Redis URL, use rediss:// or redis:// on loopback";
    let url = url::Url::parse(raw).map_err(|_| invalid)?;
    let local = matches!(url.host_str(), Some("127.0.0.1" | "localhost"));
    if !(url.scheme() == "rediss" || (local && url.scheme() == "redis"))
        || url.fragment().is_some()
        || url.query().is_some()
        || url.port() == Some(0)
        || !url
            .path()
            .trim_start_matches('/')
            .bytes()
            .all(|c| c.is_ascii_digit())
        || url.path().matches('/').count() > 1
    {
        return Err(invalid.into());
    }
    let mut config = Config::from_url_centralized(raw).map_err(|_| invalid)?;
    if !local && config.tls.is_none() {
        return Err(invalid.into());
    }
    config.fail_fast = false;
    Ok(config)
}

impl RedisStore {
    pub(super) fn from_env(options: &RedisCacheConfig) -> Result<Self, String> {
        let raw = std::env::var(&options.url_env)
            .map_err(|_| "Redis URL environment variable missing")?;
        Self::new(options, &raw)
    }

    fn new(options: &RedisCacheConfig, raw: &str) -> Result<Self, String> {
        let deadline = Duration::from_millis(options.timeout_ms);
        // With fail_fast disabled Fred applies backoff even before the first
        // connection. Keep that delay well below the cache operation deadline.
        let mut backoff = ReconnectPolicy::new_exponential(0, 1, 10_000, 2);
        backoff.set_jitter(4);
        let client = Builder::from_config(connection(raw)?)
            .set_policy(backoff)
            .with_connection_config(|cfg| {
                cfg.connection_timeout = Duration::from_secs(2);
                cfg.internal_command_timeout = Duration::from_secs(2);
                cfg.max_command_attempts = 1;
                cfg.max_command_buffer_len = 1024;
            })
            .with_performance_config(|cfg| cfg.default_command_timeout = deadline)
            .build()
            .map_err(|_| "cannot configure Redis cache")?;
        Ok(Self {
            client,
            driver: OnceLock::new(),
            namespace: options.namespace.clone(),
            deadline,
        })
    }

    async fn ready(&self) -> Result<(), ()> {
        if self.driver.get().is_some() {
            return self.client.is_connected().then_some(()).ok_or(());
        }
        self.driver.get_or_init(|| self.client.connect());
        self.client.wait_for_connect().await.map_err(|_| ())
    }

    fn key(&self, id: &str) -> String {
        format!("connectllm:{}:responses:v1:{id}", self.namespace)
    }

    pub(super) async fn read(&self, id: &str) -> Result<Option<Item>, ()> {
        let mut data: Bytes = timeout(self.deadline, async {
            self.ready().await?;
            // Inclusive end requests one extra byte to detect oversized values.
            self.client
                .getrange(self.key(id), 0, HEADER + MAX_BYTES)
                .await
                .map_err(|_| ())
        })
        .await
        .map_err(|_| ())??;
        if data.is_empty() {
            return Ok(None);
        }
        if data.len() <= HEADER || data.len() > HEADER + MAX_BYTES {
            return Err(());
        }
        let cost = data.get_u64();
        let latency = data.get_u64();
        serde_json::from_slice::<serde_json::Value>(&data).map_err(|_| ())?;
        Ok(Some(Item {
            body: data,
            cost,
            latency,
        }))
    }

    pub(super) async fn write(&self, id: &str, item: Item, ttl: u64) -> Result<(), ()> {
        let mut data = BytesMut::with_capacity(HEADER + item.body.len());
        data.put_u64(item.cost);
        data.put_u64(item.latency);
        data.extend_from_slice(&item.body);
        timeout(self.deadline, async {
            self.ready().await?;
            self.client
                .set::<(), _, _>(
                    self.key(id),
                    data.freeze(),
                    Some(Expiration::EX(ttl as i64)),
                    None,
                    false,
                )
                .await
                .map_err(|_| ())
        })
        .await
        .map_err(|_| ())?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn redis_requires_exclusive_storage_and_deployment_revisions() {
        use crate::{ResponseCacheConfig, Reuse};
        let mut config = ResponseCacheConfig {
            mode: Reuse::Request,
            redis: Some(RedisCacheConfig {
                url_env: "CACHE_URL".into(),
                namespace: "staging".into(),
                timeout_ms: 100,
            }),
            ..Default::default()
        };
        assert!(config.validate().is_err());
        config.revisions.insert("endpoint".into(), "1".into());
        config.validate().unwrap();
        config.sqlite_path = Some("responses.sqlite".into());
        assert!(config.validate().is_err());
        config.sqlite_path = None;
        config.redis.as_mut().unwrap().namespace = "a:b".into();
        assert!(config.validate().is_err());
    }

    #[tokio::test]
    async fn stalled_redis_bypasses_storage_and_counts_errors() {
        use super::super::Cache;
        use std::sync::atomic::Ordering;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let options = RedisCacheConfig {
            url_env: "UNUSED".into(),
            namespace: "test".into(),
            timeout_ms: 30,
        };
        let cache = Cache {
            shared: Some(
                RedisStore::new(
                    &options,
                    &format!("redis://{}", listener.local_addr().unwrap()),
                )
                .unwrap(),
            ),
            ..Default::default()
        };
        timeout(Duration::from_secs(1), async {
            assert!(cache.read("unknown").await.is_none());
            cache
                .write(
                    "unknown".into(),
                    Item {
                        body: Bytes::from_static(b"{}"),
                        cost: 0,
                        latency: 0,
                    },
                )
                .await;
        })
        .await
        .unwrap();
        assert_eq!(cache.errors.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn remote_plaintext_and_url_options_are_rejected_without_echoing_secrets() {
        for url in [
            "redis://user:private@example.org",
            "rediss://example.org/#private",
            "http://private",
        ] {
            assert!(!connection(url).err().unwrap().contains("private"));
        }
        assert!(connection("redis://127.0.0.1:6379/0").is_ok());
        assert!(connection("rediss://example.org/1").unwrap().tls.is_some());
    }
}
