//! Request signers for API keys, bearer tokens and refreshing token sources.
//!
//! Every signer implements [`AuthSigner`] and carries a [`TrustedHostPolicy`]: the transport
//! refuses to send a signed request to a host the policy does not allow, so a credential cannot
//! leak to a redirect target or a misconfigured base URL. Secrets are held as
//! [`SecretString`], which redacts itself in `Debug` output. Signers for cloud credentials
//! (AWS SigV4, GCP, Azure) live in `cloud_auth`, behind their cargo features.

use connectllm_core::{AuthSigner, BoxFuture, LlmError, SecretString, TrustedHostPolicy};
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock};

/// No-op signer for unauthenticated local runtimes (Ollama, LM Studio, llama.cpp).
/// Defaults to `TrustedHostPolicy::localhost_only()`.
#[derive(Debug, Clone)]
pub struct NoAuthSigner {
    policy: TrustedHostPolicy,
}

impl NoAuthSigner {
    /// A signer that adds nothing and allows only loopback hosts (`localhost`, `127.0.0.1`,
    /// `::1`).
    pub fn localhost() -> Self {
        Self {
            policy: TrustedHostPolicy::localhost_only(),
        }
    }

    /// A signer that adds nothing and allows the hosts in `policy`, for an unauthenticated
    /// runtime on another machine.
    pub fn with_policy(policy: TrustedHostPolicy) -> Self {
        Self { policy }
    }
}

impl AuthSigner for NoAuthSigner {
    fn signs_body(&self) -> bool {
        false
    }
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }

    fn sign_request<'a>(
        &'a self,
        _req: &'a mut http::Request<Vec<u8>>,
        _refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Static or environment-loaded `Authorization: Bearer <token>` signer.
#[derive(Debug, Clone)]
pub struct BearerAuthSigner {
    token: SecretString,
    policy: TrustedHostPolicy,
}

impl BearerAuthSigner {
    /// Sends `token` as `Authorization: Bearer <token>` to hosts that `policy` allows.
    ///
    /// The token is not validated here; a token that is not a valid header value fails each
    /// request with [`LlmError::InvalidRequest`].
    pub fn new(token: impl Into<SecretString>, policy: TrustedHostPolicy) -> Self {
        Self {
            token: token.into(),
            policy,
        }
    }

    /// Reads the token from the environment variable `var` once, now.
    ///
    /// # Errors
    ///
    /// [`LlmError::AuthExpired`] if `var` is unset, not valid Unicode, or blank.
    pub fn from_env(var: &str, policy: TrustedHostPolicy) -> Result<Self, LlmError> {
        let val = std::env::var(var).map_err(|_| {
            LlmError::auth_expired(format!("required environment variable `{var}` is not set"))
        })?;
        if val.trim().is_empty() {
            return Err(LlmError::auth_expired(format!(
                "environment variable `{var}` is empty"
            )));
        }
        Ok(Self::new(val, policy))
    }
}

impl AuthSigner for BearerAuthSigner {
    fn signs_body(&self) -> bool {
        false
    }
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }

    fn sign_request<'a>(
        &'a self,
        req: &'a mut http::Request<Vec<u8>>,
        _refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let mut value = HeaderValue::from_str(&format!(
                "Bearer {}",
                self.token.expose_secret()
            ))
            .map_err(|err| {
                LlmError::invalid_request(format!("invalid bearer token header value: {err}"))
            })?;
            value.set_sensitive(true);
            req.headers_mut().insert(AUTHORIZATION, value);
            Ok(())
        })
    }
}

/// Static or environment-loaded custom header signer (e.g. `x-api-key`, `x-goog-api-key`).
#[derive(Debug, Clone)]
pub struct HeaderAuthSigner {
    header: HeaderName,
    value: SecretString,
    policy: TrustedHostPolicy,
}

impl HeaderAuthSigner {
    /// Sends `value` verbatim in the header `header_name` to hosts that `policy` allows.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] if `header_name` is not a valid HTTP header name. A value
    /// that is not a valid header value fails each request instead.
    pub fn new(
        header_name: &str,
        value: impl Into<SecretString>,
        policy: TrustedHostPolicy,
    ) -> Result<Self, LlmError> {
        let header = HeaderName::from_bytes(header_name.as_bytes()).map_err(|err| {
            LlmError::invalid_request(format!("invalid header name `{header_name}`: {err}"))
        })?;
        Ok(Self {
            header,
            value: value.into(),
            policy,
        })
    }

    /// Reads the header value from the environment variable `var` once, now.
    ///
    /// # Errors
    ///
    /// [`LlmError::AuthExpired`] if `var` is unset, not valid Unicode, or blank, and
    /// [`LlmError::InvalidRequest`] if `header_name` is not a valid HTTP header name.
    pub fn from_env(
        header_name: &str,
        var: &str,
        policy: TrustedHostPolicy,
    ) -> Result<Self, LlmError> {
        let val = std::env::var(var).map_err(|_| {
            LlmError::auth_expired(format!("required environment variable `{var}` is not set"))
        })?;
        if val.trim().is_empty() {
            return Err(LlmError::auth_expired(format!(
                "environment variable `{var}` is empty"
            )));
        }
        Self::new(header_name, val, policy)
    }
}

impl AuthSigner for HeaderAuthSigner {
    fn signs_body(&self) -> bool {
        false
    }
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }

    fn sign_request<'a>(
        &'a self,
        req: &'a mut http::Request<Vec<u8>>,
        _refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let mut value = HeaderValue::from_str(self.value.expose_secret()).map_err(|err| {
                LlmError::invalid_request(format!("invalid auth header value: {err}"))
            })?;
            value.set_sensitive(true);
            req.headers_mut().insert(self.header.clone(), value);
            Ok(())
        })
    }
}

/// A token from a [`TokenSource`], with how long it stays valid and any headers that must
/// accompany it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AccessToken {
    /// The token itself.
    pub token: SecretString,
    /// How long the token stays valid from when it was fetched, when the issuer says.
    pub expires_in: Option<Duration>,
    /// Non-secret headers sent with every request signed with this token, such as Google's
    /// `x-goog-user-project` quota project.
    pub headers: Vec<(HeaderName, HeaderValue)>,
}

impl AccessToken {
    /// A token with no known lifetime and no extra headers.
    pub fn new(token: impl Into<SecretString>) -> Self {
        Self {
            token: token.into(),
            expires_in: None,
            headers: Vec::new(),
        }
    }

    /// Records that the token stays valid for `expires_in` from now.
    pub fn with_expires_in(mut self, expires_in: Duration) -> Self {
        self.expires_in = Some(expires_in);
        self
    }

    /// Adds a header to send with the token.
    pub fn with_header(mut self, name: HeaderName, value: HeaderValue) -> Self {
        self.headers.push((name, value));
        self
    }
}

/// How long to reuse a credential that stays valid for `lifetime`: until about five minutes
/// before it expires (with up to a minute of random jitter, so a fleet does not refresh in
/// step), and never past half of a short lifetime or a minute, whichever is less.
pub(crate) fn refresh_after(lifetime: Duration) -> Duration {
    const SKEW: Duration = Duration::from_secs(300);
    const MIN: Duration = Duration::from_secs(60);
    let mut jitter = [0u8; 1];
    let _ = aws_lc_rs::rand::fill(&mut jitter);
    let skew = SKEW + Duration::from_millis(u64::from(jitter[0]) * 60_000 / 255);
    lifetime.saturating_sub(skew).max(MIN.min(lifetime / 2))
}

/// Pluggable async token supplier (GCP ADC / `gcloud`, AWS STS, Azure Entra ID, OAuth refresh).
///
/// Wrap one in [`DynamicTokenSigner`] to cache its tokens and attach them to requests.
pub trait TokenSource: Send + Sync {
    /// Returns a current token. `force_refresh` is `true` after the provider rejected the
    /// previous token, so the source must not return a token from its own cache.
    fn fetch_token<'a>(
        &'a self,
        force_refresh: bool,
    ) -> BoxFuture<'a, Result<SecretString, LlmError>>;

    /// Returns a current token with its lifetime and headers, like
    /// [`fetch_token`](Self::fetch_token). [`DynamicTokenSigner`] calls this one. The default
    /// wraps `fetch_token` with no lifetime and no headers; sources that know more override it.
    fn fetch_access_token<'a>(
        &'a self,
        force_refresh: bool,
    ) -> BoxFuture<'a, Result<AccessToken, LlmError>> {
        Box::pin(async move { Ok(AccessToken::new(self.fetch_token(force_refresh).await?)) })
    }
}

#[derive(Clone)]
struct CachedToken {
    token: AccessToken,
    fetched_at: Instant,
    /// Refetch once the token is this old, from its reported lifetime.
    refresh_after: Option<Duration>,
}

/// Signs requests with tokens from a [`TokenSource`], caching the last token.
///
/// A cached token is reused until about five minutes before the lifetime the source reports
/// (see [`AccessToken::expires_in`]) or until its TTL (see [`with_ttl`](Self::with_ttl))
/// elapses, whichever comes first; with neither it is reused until a request is signed with
/// `refresh == true`, which the transport does
/// once after a provider answers `401` (or an AWS `ExpiredToken` `403`). Concurrent refreshes are deduplicated: callers
/// that wait for the refresh reuse the token fetched while they waited instead of fetching again,
/// and callers with a still-valid cached token never wait for a refresh in flight.
pub struct DynamicTokenSigner {
    source: Arc<dyn TokenSource>,
    header: HeaderName,
    bearer_prefix: bool,
    policy: TrustedHostPolicy,
    ttl: Option<Duration>,
    cached: RwLock<Option<CachedToken>>,
    /// Serializes refreshes; the cache lock is never held across the fetch.
    refresh_gate: Mutex<()>,
}

impl DynamicTokenSigner {
    /// Sends each token as `Authorization: Bearer <token>` to hosts that `policy` allows.
    pub fn bearer(source: Arc<dyn TokenSource>, policy: TrustedHostPolicy) -> Self {
        Self {
            source,
            header: AUTHORIZATION,
            bearer_prefix: true,
            policy,
            ttl: None,
            cached: RwLock::new(None),
            refresh_gate: Mutex::new(()),
        }
    }

    /// Sends each token verbatim in the header `header_name` to hosts that `policy` allows.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] if `header_name` is not a valid HTTP header name.
    pub fn header(
        source: Arc<dyn TokenSource>,
        header_name: &str,
        policy: TrustedHostPolicy,
    ) -> Result<Self, LlmError> {
        let header = HeaderName::from_bytes(header_name.as_bytes()).map_err(|err| {
            LlmError::invalid_request(format!("invalid header name `{header_name}`: {err}"))
        })?;
        Ok(Self {
            source,
            header,
            bearer_prefix: false,
            policy,
            ttl: None,
            cached: RwLock::new(None),
            refresh_gate: Mutex::new(()),
        })
    }

    /// Refetches the token once it is `ttl` old, measured from when it was fetched. Set it
    /// below the token's real lifetime so a token never expires in flight.
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    fn is_expired(&self, entry: &CachedToken) -> bool {
        let age = entry.fetched_at.elapsed();
        self.ttl.is_some_and(|ttl| age >= ttl) || entry.refresh_after.is_some_and(|at| age >= at)
    }
}

impl AuthSigner for DynamicTokenSigner {
    fn signs_body(&self) -> bool {
        false
    }
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }

    fn sign_request<'a>(
        &'a self,
        req: &'a mut http::Request<Vec<u8>>,
        refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let started_at = Instant::now();
            let cached_hit = if !refresh {
                let guard = self.cached.read().await;
                guard
                    .as_ref()
                    .filter(|c| !self.is_expired(c))
                    .map(|c| c.token.clone())
            } else {
                None
            };

            let token = match cached_hit {
                Some(t) => t,
                None => {
                    let _refreshing = self.refresh_gate.lock().await;
                    let reusable = {
                        let guard = self.cached.read().await;
                        guard
                            .as_ref()
                            .filter(|existing| {
                                if refresh {
                                    existing.fetched_at > started_at
                                } else {
                                    !self.is_expired(existing)
                                }
                            })
                            .map(|existing| existing.token.clone())
                    };
                    if let Some(token) = reusable {
                        token
                    } else {
                        let requested_at = Instant::now();
                        let fresh = self.source.fetch_access_token(refresh).await?;
                        // The lifetime runs from the request; the age from the response, which
                        // also tells waiting refreshers that this token is newer than their start.
                        let elapsed = requested_at.elapsed();
                        *self.cached.write().await = Some(CachedToken {
                            refresh_after: fresh
                                .expires_in
                                .map(|lifetime| refresh_after(lifetime).saturating_sub(elapsed)),
                            token: fresh.clone(),
                            fetched_at: Instant::now(),
                        });
                        fresh
                    }
                }
            };

            let secret = token.token.expose_secret();
            let mut header_val = if self.bearer_prefix {
                HeaderValue::from_str(&format!("Bearer {secret}"))
            } else {
                HeaderValue::from_str(secret)
            }
            .map_err(|err| {
                LlmError::invalid_request(format!("invalid dynamic token header value: {err}"))
            })?;

            header_val.set_sensitive(true);
            req.headers_mut().insert(self.header.clone(), header_val);
            for (name, value) in token.headers {
                req.headers_mut().insert(name, value);
            }
            Ok(())
        })
    }
}
