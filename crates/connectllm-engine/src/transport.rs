//! The HTTP transport every adapter sends through, and the raw pass-through endpoint.
//!
//! [`HttpTransport`] wraps a `reqwest` client on `rustls`. It never follows redirects, checks
//! every URL against the signer's [`TrustedHostPolicy`](connectllm_core::TrustedHostPolicy)
//! before and after signing, rejects URL paths with dot segments, caps response bodies at
//! [`TransportConfig::max_response_bytes`], honours the call's cancellation token, and re-signs
//! and resends a request once with a refreshed credential after a `401` (or an AWS
//! `ExpiredToken` `403`). Error bodies are redacted before they reach an [`LlmError`].
//! It does not retry otherwise; retries belong to the retry interceptor.
//!
//! [`RawHttpEndpoint`] exposes a provider's own API through [`RawTransport`] without letting
//! callers change the host or set credential headers.

use bytes::Bytes;
use connectllm_core::{
    AuthSigner, BoxFuture, BoxStream, CallContext, ErrorProvenance, LlmError, RawHttpRequest,
    RawHttpResponse, RawHttpStreamResponse, RawTransport,
};
use futures_util::StreamExt;
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "gemini",
    feature = "aws-auth",
    all(feature = "batch", feature = "gcp-auth")
))]
use percent_encoding::utf8_percent_encode;
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "gemini",
    feature = "aws-auth",
    feature = "gcp-auth"
))]
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC};
use reqwest::{Certificate, Identity, Proxy, redirect};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

/// Settings for [`HttpTransport::new`]. Start from [`TransportConfig::default`] and set fields.
#[derive(Clone)]
#[non_exhaustive]
pub struct TransportConfig {
    /// Time allowed to open the TCP and TLS connection. Default 10 seconds.
    pub connect_timeout: Duration,
    /// Longest wait for any single read: the response headers or the next body chunk. A
    /// unary request must also finish within this time overall. A stream may run for as long
    /// as chunks keep arriving, so a long generation is not cut off. Default 120 seconds.
    pub request_timeout: Duration,
    /// Largest unary response body read, in bytes; a larger body fails with
    /// [`LlmError::Transient`]. Default 32 MiB.
    pub max_response_bytes: usize,
    /// Largest total size of a streamed response body, in bytes, summed over its chunks; a
    /// longer stream fails with [`LlmError::Transient`] once it passes the cap. It bounds the
    /// memory a stream's decoders and accumulators can reach, including provider-native
    /// blocks held until they complete. Default 256 MiB.
    pub max_stream_bytes: usize,
    /// Proxy URL for every request. When `None`, the
    /// `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` environment variables apply.
    pub proxy_url: Option<String>,
    /// Extra PEM root certificate trusted in addition to the built-in roots, for example a
    /// corporate TLS-inspecting proxy's CA.
    pub root_ca_pem: Option<Vec<u8>>,
    /// PEM client certificate and private key, concatenated, for mutual TLS.
    pub client_identity_pem: Option<Vec<u8>>,
    /// Headers added to every request, before the adapter's and the signer's headers.
    pub default_headers: Vec<(String, String)>,
}

impl TransportConfig {
    /// Sets [`connect_timeout`](Self::connect_timeout).
    #[must_use]
    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
        self
    }

    /// Sets [`request_timeout`](Self::request_timeout).
    #[must_use]
    pub fn with_request_timeout(mut self, request_timeout: Duration) -> Self {
        self.request_timeout = request_timeout;
        self
    }

    /// Sets [`max_response_bytes`](Self::max_response_bytes).
    #[must_use]
    pub fn with_max_response_bytes(mut self, max_response_bytes: usize) -> Self {
        self.max_response_bytes = max_response_bytes;
        self
    }

    /// Sets [`max_stream_bytes`](Self::max_stream_bytes).
    #[must_use]
    pub fn with_max_stream_bytes(mut self, max_stream_bytes: usize) -> Self {
        self.max_stream_bytes = max_stream_bytes;
        self
    }

    /// Sets [`proxy_url`](Self::proxy_url).
    #[must_use]
    pub fn with_proxy_url(mut self, proxy_url: impl Into<String>) -> Self {
        self.proxy_url = Some(proxy_url.into());
        self
    }

    /// Sets [`root_ca_pem`](Self::root_ca_pem).
    #[must_use]
    pub fn with_root_ca_pem(mut self, root_ca_pem: impl Into<Vec<u8>>) -> Self {
        self.root_ca_pem = Some(root_ca_pem.into());
        self
    }

    /// Sets [`client_identity_pem`](Self::client_identity_pem).
    #[must_use]
    pub fn with_client_identity_pem(mut self, client_identity_pem: impl Into<Vec<u8>>) -> Self {
        self.client_identity_pem = Some(client_identity_pem.into());
        self
    }

    /// Adds a header sent on every request, see [`default_headers`](Self::default_headers).
    #[must_use]
    pub fn with_default_header(
        mut self,
        name: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.default_headers.push((name.into(), value.into()));
        self
    }
}

impl std::fmt::Debug for TransportConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransportConfig")
            .field("connect_timeout", &self.connect_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .field("max_stream_bytes", &self.max_stream_bytes)
            .finish_non_exhaustive()
    }
}
impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(120),
            max_response_bytes: 32 * 1024 * 1024,
            max_stream_bytes: 256 * 1024 * 1024,
            proxy_url: None,
            root_ca_pem: None,
            client_identity_pem: None,
            default_headers: Vec::new(),
        }
    }
}

/// The `rustls` HTTP client that adapters send requests through. Cloning is cheap and shares
/// the connection pool.
///
/// Redirects are never followed, so credentials cannot be forwarded to a redirect target.
#[derive(Clone)]
pub struct HttpTransport {
    client: reqwest::Client,
    /// A proxy-free client for loopback and private-network hosts; see [`Self::client_for`].
    direct: Option<reqwest::Client>,
    default_headers: Vec<(HeaderName, HeaderValue)>,
    max_response_bytes: usize,
    max_stream_bytes: usize,
    /// Overall deadline for a unary request; `None` for a caller-built client.
    unary_timeout: Option<Duration>,
}

impl HttpTransport {
    /// Builds a transport from `config`, honouring `proxy_url` or the proxy environment
    /// variables.
    ///
    /// # Errors
    ///
    /// [`LlmError::InvalidRequest`] for an invalid proxy URL, root CA PEM, client identity PEM
    /// or default header, and [`LlmError::Transient`] if the TLS client cannot be built.
    pub fn new(config: TransportConfig) -> Result<Self, LlmError> {
        Self::build(config, true)
    }

    /// Builds a transport that never uses a proxy: neither `proxy_url` nor the `HTTP_PROXY`,
    /// `HTTPS_PROXY` and `ALL_PROXY` environment variables, which reqwest honours by default.
    ///
    /// Use it for link-local cloud metadata endpoints (EC2 IMDS, ECS container credentials, GCE
    /// metadata), which must be reached directly and whose responses carry credentials.
    pub fn without_proxy(config: TransportConfig) -> Result<Self, LlmError> {
        Self::build(config, false)
    }

    /// Wraps a caller-built reqwest client, for example one shared with the rest of an
    /// application. Proxy, TLS and timeout settings come from `client`; responses and streams
    /// are capped at the default [`TransportConfig::max_response_bytes`] and
    /// [`TransportConfig::max_stream_bytes`].
    ///
    /// Build `client` with `redirect(reqwest::redirect::Policy::none())`, as
    /// [`HttpTransport::new`] does: signers attach credentials to every request, and a client
    /// that follows redirects would send them on to the redirect target.
    pub fn from_reqwest(client: reqwest::Client) -> Self {
        Self {
            client,
            direct: None,
            default_headers: Vec::new(),
            max_response_bytes: TransportConfig::default().max_response_bytes,
            max_stream_bytes: TransportConfig::default().max_stream_bytes,
            unary_timeout: None,
        }
    }

    /// The client for a request to `url`: the proxy-free one for a loopback or private-network
    /// literal IP (and `localhost`), otherwise the main one.
    fn client_for(&self, url: &str) -> &reqwest::Client {
        match &self.direct {
            Some(direct) if is_local_network_url(url) => direct,
            _ => &self.client,
        }
    }

    fn build(config: TransportConfig, allow_proxy: bool) -> Result<Self, LlmError> {
        Self::build_with(config, allow_proxy, None)
    }

    /// `system_proxy` stands in for the proxy environment variables in tests.
    fn build_with(
        config: TransportConfig,
        allow_proxy: bool,
        system_proxy: Option<&str>,
    ) -> Result<Self, LlmError> {
        let new_builder = |proxy: bool| -> Result<reqwest::ClientBuilder, LlmError> {
            // Redirects are disabled unconditionally so auth headers can never be
            // forwarded to an untrusted redirect target.
            let mut builder = reqwest::Client::builder()
                .redirect(redirect::Policy::none())
                .connect_timeout(config.connect_timeout)
                // An idle limit rather than a total one: `.timeout()` would also cover the
                // body and kill any stream that runs longer than `request_timeout`.
                .read_timeout(config.request_timeout);

            if !proxy {
                builder = builder.no_proxy();
            } else if let Some(proxy_url) = config.proxy_url.as_deref().or(system_proxy) {
                let proxy = Proxy::all(proxy_url).map_err(|err| {
                    LlmError::invalid_request(format!("invalid proxy URL: {}", err.without_url()))
                })?;
                builder = builder.proxy(proxy);
            }

            if let Some(ca_pem) = &config.root_ca_pem {
                let cert = Certificate::from_pem(ca_pem).map_err(|err| {
                    LlmError::invalid_request(format!("invalid root CA PEM: {err}"))
                })?;
                builder = builder.add_root_certificate(cert);
            }

            if let Some(id_pem) = &config.client_identity_pem {
                let identity = Identity::from_pem(id_pem).map_err(|err| {
                    LlmError::invalid_request(format!("invalid mTLS identity PEM: {err}"))
                })?;
                builder = builder.identity(identity);
            }
            Ok(builder)
        };
        let build_client = |builder: reqwest::ClientBuilder| {
            builder.build().map_err(|err| {
                LlmError::transient(format!("failed to build rustls HTTP client: {err}"))
            })
        };

        let client = build_client(new_builder(allow_proxy)?)?;
        // Local runtimes are reached directly even when the environment names a proxy, so a
        // prompt for `http://127.0.0.1:1234` is not sent to a corporate proxy. An explicit
        // `proxy_url` is the caller's choice and applies to every host.
        let direct = if allow_proxy && config.proxy_url.is_none() {
            Some(build_client(new_builder(false)?)?)
        } else {
            None
        };

        let mut default_headers = Vec::with_capacity(config.default_headers.len());
        for (k, v) in config.default_headers {
            let name = HeaderName::from_bytes(k.as_bytes()).map_err(|err| {
                LlmError::invalid_request(format!("invalid default header name `{k}`: {err}"))
            })?;
            let val = HeaderValue::from_str(&v).map_err(|err| {
                LlmError::invalid_request(format!("invalid default header value for `{k}`: {err}"))
            })?;
            default_headers.push((name, val));
        }

        Ok(Self {
            client,
            direct,
            default_headers,
            max_response_bytes: config.max_response_bytes,
            max_stream_bytes: config.max_stream_bytes,
            unary_timeout: Some(config.request_timeout),
        })
    }

    /// Appends `relative_path` to `base_url`, rejecting any path that could climb out of the
    /// base path: literal or percent-encoded dot segments (`..`, `%2e%2e`, `.%2E`), control
    /// characters and whitespace. The joined URL is parsed and normalized, and must still sit
    /// under the base URL's path.
    pub(crate) fn join_endpoint_url(
        base_url: &str,
        relative_path: &str,
    ) -> Result<String, LlmError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let invalid =
            || LlmError::invalid_request(format!("invalid relative path `{relative_path}`"));
        let path_only = relative_path.split(['?', '#']).next().unwrap_or("");
        if !relative_path.starts_with('/')
            || has_dot_segment(path_only)
            || relative_path
                .chars()
                .any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(invalid());
        }
        let joined = format!("{trimmed_base}{relative_path}");
        if let Ok(base) = url::Url::parse(trimmed_base) {
            let parsed = url::Url::parse(&joined).map_err(|_| invalid())?;
            let base_path = base.path().trim_end_matches('/');
            let joined_path = parsed.path();
            let under_base = joined_path == base_path
                || joined_path
                    .strip_prefix(base_path)
                    .is_some_and(|rest| rest.starts_with('/'));
            if parsed.origin() != base.origin() || !under_base {
                return Err(invalid());
            }
        }
        Ok(joined)
    }

    async fn read_bounded_body(
        &self,
        ctx: &CallContext,
        resp: reqwest::Response,
        endpoint: &str,
        model: Option<&str>,
        status: StatusCode,
    ) -> Result<Bytes, LlmError> {
        let max_bytes = self.max_response_bytes;
        if let Some(len) = resp.content_length()
            && len as usize > max_bytes
        {
            return Err(LlmError::Transient {
                message: format!("response body exceeded max_response_bytes ({len} > {max_bytes})"),
                provenance: Box::new({
                    let mut prov = ErrorProvenance::default();
                    prov.endpoint = Some(endpoint.to_string());
                    prov.model = model.map(str::to_string);
                    prov.http_status = Some(status.as_u16());
                    prov
                }),
            });
        }
        collect_bounded_chunks(
            ctx,
            resp.bytes_stream()
                .map(|chunk| chunk.map_err(reqwest::Error::without_url)),
            max_bytes,
            endpoint,
            model,
            status,
        )
        .await
    }
}

/// Collects chunks from a byte stream while enforcing `max_bytes` and `ctx.cancel`.
pub(crate) async fn collect_bounded_chunks<S, E>(
    ctx: &CallContext,
    stream: S,
    max_bytes: usize,
    endpoint: &str,
    model: Option<&str>,
    status: StatusCode,
) -> Result<Bytes, LlmError>
where
    S: futures_core::Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    let mut stream = stream;
    let mut buf = Vec::new();
    loop {
        let next_chunk = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(LlmError::Cancelled),
            chunk = stream.next() => chunk,
        };
        match next_chunk {
            Some(Ok(chunk)) => {
                if buf.len().saturating_add(chunk.len()) > max_bytes {
                    return Err(LlmError::Transient {
                        message: format!("response body exceeded max_response_bytes ({max_bytes})"),
                        provenance: Box::new({
                            let mut prov = ErrorProvenance::default();
                            prov.endpoint = Some(endpoint.to_string());
                            prov.model = model.map(str::to_string);
                            prov.http_status = Some(status.as_u16());
                            prov
                        }),
                    });
                }
                buf.extend_from_slice(&chunk);
            }
            Some(Err(err)) => {
                return Err(LlmError::Transient {
                    message: format!("failed reading response body: {err}"),
                    provenance: Box::new({
                        let mut prov = ErrorProvenance::default();
                        prov.endpoint = Some(endpoint.to_string());
                        prov.model = model.map(str::to_string);
                        prov.http_status = Some(status.as_u16());
                        prov
                    }),
                });
            }
            None => break,
        }
    }
    Ok(Bytes::from(buf))
}

/// Whether `url` names `localhost`, a loopback address, a private IPv4 (RFC 1918) or a
/// unique-local IPv6 address written as a literal. Other host names are not resolved here.
pub(crate) fn is_local_network_url(url: &str) -> bool {
    use std::net::IpAddr;
    let Ok(parsed) = url::Url::parse(url) else {
        return false;
    };
    match parsed.host() {
        Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback() || ip.is_private(),
        Some(url::Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback() || ip.is_unique_local(),
        None => false,
    }
}

impl HttpTransport {
    #[allow(clippy::too_many_arguments)]
    async fn execute_once(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        model: Option<&str>,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
        body: Option<Bytes>,
        refresh_auth: bool,
    ) -> Result<reqwest::Response, LlmError> {
        crate::accounting::preparing_http(ctx, refresh_auth).await?;
        if ctx.cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }

        signer.host_policy().validate_url(url)?;
        reject_dot_segments_in_url(url, endpoint, model)?;

        let mut req_builder = http::Request::builder().method(method).uri(url);
        for (name, val) in &self.default_headers {
            let mut value = val.clone();
            value.set_sensitive(true);
            req_builder = req_builder.header(name, value);
        }
        for (k, v) in extra_headers {
            req_builder = req_builder.header(k.as_str(), v.as_str());
        }
        if !ctx.request_id.is_empty() {
            req_builder = req_builder.header("x-client-request-id", ctx.request_id.as_str());
        }
        if let Some(traceparent) = &ctx.traceparent {
            req_builder = req_builder.header("traceparent", traceparent.as_str());
        }

        let payload = body.unwrap_or_default();
        let signs_body = signer.signs_body();
        let mut http_req = req_builder
            .body(if signs_body {
                payload.to_vec()
            } else {
                Vec::new()
            })
            .map_err(|err| LlmError::InvalidRequest {
                message: format!("failed to construct HTTP request: {err}"),
                provenance: Box::new({
                    let mut prov = ErrorProvenance::default();
                    prov.endpoint = Some(endpoint.to_string());
                    prov.model = model.map(str::to_string);
                    prov
                }),
            })?;

        // Credential fetches made while signing are not this attempt's provider traffic.
        crate::accounting::detached(signer.sign_request(&mut http_req, refresh_auth)).await?;

        let (parts, signed_body) = http_req.into_parts();
        let bytes_body = if signs_body {
            Bytes::from(signed_body)
        } else {
            payload
        };
        let final_url = parts.uri.to_string();
        signer.host_policy().validate_url(&final_url)?;
        reject_dot_segments_in_url(&final_url, endpoint, model)?;
        let mut reqwest_builder = self
            .client_for(&final_url)
            .request(parts.method, &final_url);
        for (name, value) in &parts.headers {
            reqwest_builder = reqwest_builder.header(name, value);
        }
        if !bytes_body.is_empty() {
            reqwest_builder = reqwest_builder.body(bytes_body);
        }

        crate::accounting::http_sent();
        let send_fut = reqwest_builder.send();
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(LlmError::Cancelled),
            res = send_fut => res.inspect(|resp| crate::accounting::http_response(resp.status(), resp.headers())).map_err(|err| LlmError::Transient {
                message: format!("HTTP transport error: {}",err.without_url()),
                provenance: Box::new({ let mut prov = ErrorProvenance::default(); prov.endpoint = Some(endpoint.to_string()); prov.model = model.map(str::to_string); prov }),
            }),
        }
    }

    /// Sends one request and reads the whole response body.
    ///
    /// Adds `content-type: application/json` when there is a body and `extra_headers` sets
    /// none. `endpoint` and `model` only label errors. The request is signed by `signer`, and
    /// both the URL and the signed URL must pass the signer's host policy. After a `401`, or a
    /// `403` carrying AWS `ExpiredToken`, the request is signed again with `refresh == true` and
    /// sent once more.
    ///
    /// # Errors
    ///
    /// [`LlmError::Cancelled`] when `ctx` is cancelled; [`LlmError::InvalidRequest`] for a URL
    /// the host policy refuses or with a dot segment; [`LlmError::Transient`] for connection
    /// failures and bodies over [`TransportConfig::max_response_bytes`]; and, for a non-2xx
    /// status, the error the status and body map to, with the body redacted.
    #[allow(clippy::too_many_arguments)]
    pub async fn send_json(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        model: Option<&str>,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
        body: Option<Vec<u8>>,
    ) -> Result<(StatusCode, HeaderMap, Bytes), LlmError> {
        let call = self.send_json_untimed(
            ctx,
            signer,
            endpoint,
            model,
            url,
            method,
            extra_headers,
            body,
        );
        match self.unary_timeout {
            Some(limit) => tokio::time::timeout(limit, call).await.map_err(|_| {
                LlmError::transient(format!(
                    "HTTP request to {endpoint} did not finish within {}s",
                    limit.as_secs()
                ))
            })?,
            None => call.await,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_json_untimed(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        model: Option<&str>,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
        body: Option<Vec<u8>>,
    ) -> Result<(StatusCode, HeaderMap, Bytes), LlmError> {
        let mut headers = Vec::with_capacity(extra_headers.len() + 1);
        if body.is_some()
            && !extra_headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        {
            headers.push(("content-type".to_string(), "application/json".to_string()));
        }
        headers.extend(extra_headers.iter().cloned());

        let body = body.map(Bytes::from);
        let mut resp = self
            .execute_once(
                ctx,
                signer,
                endpoint,
                model,
                url,
                method.clone(),
                &headers,
                body.clone(),
                false,
            )
            .await?;

        if should_refresh_auth(&resp) {
            resp = self
                .execute_once(
                    ctx, signer, endpoint, model, url, method, &headers, body, true,
                )
                .await?;
        }

        let status = resp.status();
        let resp_headers = resp.headers().clone();
        let bytes = self
            .read_bounded_body(ctx, resp, endpoint, model, status)
            .await?;

        if !status.is_success() {
            return Err(classify_http_error(
                status,
                &resp_headers,
                &bytes,
                endpoint,
                model,
            ));
        }

        Ok((status, resp_headers, bytes))
    }

    /// Sends one request once and returns its status, headers and body whatever the status:
    /// no retry after a `401` and no error for a non-2xx status. For credential flows that
    /// read a challenge (Azure Arc managed identity's `401` with `WWW-Authenticate`). The
    /// host policy, cancellation and the response size cap apply as in
    /// [`send_json`](Self::send_json).
    #[cfg(feature = "azure-auth")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn send_unchecked(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
    ) -> Result<(StatusCode, HeaderMap, Bytes), LlmError> {
        let resp = self
            .execute_once(
                ctx,
                signer,
                endpoint,
                None,
                url,
                method,
                extra_headers,
                None,
                false,
            )
            .await?;
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = self
            .read_bounded_body(ctx, resp, endpoint, None, status)
            .await?;
        Ok((status, headers, bytes))
    }

    /// Sends one request and returns the response body as a stream of chunks.
    ///
    /// Behaves like [`send_json`](Self::send_json), and also adds `accept: text/event-stream`
    /// unless `extra_headers` sets `accept`. A non-2xx status fails before any chunk is
    /// returned. The stream ends with [`LlmError::Cancelled`] when `ctx` is cancelled and with
    /// [`LlmError::Transient`] on a read error or when the body passes
    /// [`TransportConfig::max_stream_bytes`].
    #[allow(clippy::too_many_arguments)]
    pub async fn send_stream(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        model: Option<&str>,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
        body: Option<Vec<u8>>,
    ) -> Result<
        (
            StatusCode,
            HeaderMap,
            BoxStream<'static, Result<Bytes, LlmError>>,
        ),
        LlmError,
    > {
        self.send_stream_inner(
            ctx,
            signer,
            endpoint,
            model,
            url,
            method,
            extra_headers,
            body,
            false,
        )
        .await
    }

    /// Like [`send_stream`](Self::send_stream), except that a non-2xx status is returned with
    /// its headers and its body (read up to `max_response_bytes`) as a one-chunk stream, so a
    /// pass-through proxy can relay it unchanged.
    #[allow(clippy::too_many_arguments)]
    pub async fn send_stream_passing_errors(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        model: Option<&str>,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
        body: Option<Vec<u8>>,
    ) -> Result<
        (
            StatusCode,
            HeaderMap,
            BoxStream<'static, Result<Bytes, LlmError>>,
        ),
        LlmError,
    > {
        self.send_stream_inner(
            ctx,
            signer,
            endpoint,
            model,
            url,
            method,
            extra_headers,
            body,
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_stream_inner(
        &self,
        ctx: &CallContext,
        signer: &dyn AuthSigner,
        endpoint: &str,
        model: Option<&str>,
        url: &str,
        method: Method,
        extra_headers: &[(String, String)],
        body: Option<Vec<u8>>,
        pass_errors: bool,
    ) -> Result<
        (
            StatusCode,
            HeaderMap,
            BoxStream<'static, Result<Bytes, LlmError>>,
        ),
        LlmError,
    > {
        let mut headers = Vec::with_capacity(extra_headers.len() + 2);
        if body.is_some()
            && !extra_headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        {
            headers.push(("content-type".to_string(), "application/json".to_string()));
        }
        if !extra_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("accept"))
        {
            headers.push(("accept".to_string(), "text/event-stream".to_string()));
        }
        headers.extend(extra_headers.iter().cloned());

        let body = body.map(Bytes::from);
        let mut resp = self
            .execute_once(
                ctx,
                signer,
                endpoint,
                model,
                url,
                method.clone(),
                &headers,
                body.clone(),
                false,
            )
            .await?;

        if should_refresh_auth(&resp) {
            resp = self
                .execute_once(
                    ctx, signer, endpoint, model, url, method, &headers, body, true,
                )
                .await?;
        }

        let status = resp.status();
        let resp_headers = resp.headers().clone();

        if !status.is_success() && pass_errors {
            let bytes = self
                .read_bounded_body(ctx, resp, endpoint, model, status)
                .await?;
            let once = futures_util::stream::once(async move { Ok(bytes) });
            return Ok((status, resp_headers, Box::pin(once)));
        }

        if !status.is_success() {
            let bytes = self
                .read_bounded_body(ctx, resp, endpoint, model, status)
                .await
                .unwrap_or_default();
            return Err(classify_http_error(
                status,
                &resp_headers,
                &bytes,
                endpoint,
                model,
            ));
        }

        let cancel = ctx.cancel.clone();
        let endpoint_owned = endpoint.to_string();
        let model_owned = model.map(str::to_string);
        let mut byte_stream = resp.bytes_stream();
        let max_stream_bytes = self.max_stream_bytes;
        let mut streamed_bytes = 0usize;

        let wrapped = async_stream::stream! {
            loop {
                let next_chunk = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        yield Err(LlmError::Cancelled);
                        break;
                    }
                    chunk = byte_stream.next() => chunk,
                };
                match next_chunk {
                    Some(Ok(chunk)) => {
                        streamed_bytes = streamed_bytes.saturating_add(chunk.len());
                        if streamed_bytes > max_stream_bytes {
                            yield Err(LlmError::Transient {
                                message: format!("response stream exceeded max_stream_bytes ({max_stream_bytes})"),
                                provenance: Box::new({ let mut prov = ErrorProvenance::default(); prov.endpoint = Some(endpoint_owned.clone()); prov.model = model_owned.clone(); prov.http_status = Some(status.as_u16()); prov }),
                            });
                            break;
                        }
                        yield Ok(chunk);
                    }
                    Some(Err(err)) => {
                        yield Err(LlmError::Transient {
                            message: format!("stream read error: {}",err.without_url()),
                            provenance: Box::new({ let mut prov = ErrorProvenance::default(); prov.endpoint = Some(endpoint_owned.clone()); prov.model = model_owned.clone(); prov.http_status = Some(status.as_u16()); prov }),
                        });
                        break;
                    }
                    None => break,
                }
            }
        };

        Ok((status, resp_headers, Box::pin(wrapped)))
    }
}

/// Bytes escaped in a URL path segment, and by AWS SigV4 `UriEncode()`: everything except the
/// RFC 3986 unreserved set `A-Z a-z 0-9 - _ . ~`.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "gemini",
    feature = "aws-auth",
    feature = "gcp-auth"
))]
pub(crate) const URI_ENCODE_SET: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'~');

/// Percent-encodes a single URL path segment per RFC 3986 (including `:` and `/`).
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "gemini",
    feature = "aws-auth",
    all(feature = "batch", feature = "gcp-auth")
))]
pub(crate) fn percent_encode_path_segment(input: &str) -> String {
    utf8_percent_encode(input, URI_ENCODE_SET).to_string()
}

/// Returns `true` if any `/`-separated segment of `path`, once percent-decoded, is `.` or `..`
/// or hides one behind an encoded separator (`..%2F`, `.%5C`). The `url` crate (and most
/// servers) collapse `%2e%2e` exactly like `..`, so a literal check alone can be bypassed.
pub(crate) fn has_dot_segment(path: &str) -> bool {
    path.split('/').any(|segment| {
        let decoded = percent_encoding::percent_decode_str(segment).decode_utf8_lossy();
        decoded
            .split(['/', '\\'])
            .any(|part| part == "." || part == "..")
    })
}

/// Rejects an absolute URL whose path contains a dot segment (literal or percent-encoded).
fn reject_dot_segments_in_url(
    url: &str,
    endpoint: &str,
    model: Option<&str>,
) -> Result<(), LlmError> {
    let after_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let path = after_scheme
        .find('/')
        .map(|idx| &after_scheme[idx..])
        .unwrap_or("");
    let path = path.split(['?', '#']).next().unwrap_or("");
    if has_dot_segment(path) {
        return Err(LlmError::InvalidRequest {
            message: format!("URL path contains a dot segment and was rejected: `{url}`"),
            provenance: Box::new({
                let mut prov = ErrorProvenance::default();
                prov.endpoint = Some(endpoint.to_string());
                prov.model = model.map(str::to_string);
                prov
            }),
        });
    }
    Ok(())
}

/// Validates relative path strictly so `RawTransport` can never bypass `TrustedHostPolicy`.
pub(crate) fn validate_relative_path(path: &str) -> Result<(), LlmError> {
    let path_only = path.split(['?', '#']).next().unwrap_or("");
    if !path.starts_with('/')
        || path.starts_with("//")
        || path.contains("://")
        || path.contains("..")
        || has_dot_segment(path_only)
        || path.contains('@')
        || path.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(LlmError::invalid_request(format!(
            "unsafe relative_path rejected by host policy: `{path}`"
        )));
    }
    Ok(())
}

/// Implements [`RawTransport`] for an adapter by forwarding each request to a
/// [`RawHttpEndpoint`]: `self.raw_endpoint()` by default, or the `(endpoint, request)` pair
/// that the routing expression builds from `|adapter, req|`.
macro_rules! forward_raw_transport {
    ($ty:ty) => {
        $crate::transport::forward_raw_transport!($ty, |adapter, req| (
            adapter.raw_endpoint(),
            req
        ));
    };
    ($ty:ty, |$adapter:ident, $req:ident| $route:expr) => {
        impl connectllm_core::RawTransport for $ty {
            fn send_raw<'a>(
                &'a self,
                ctx: &'a connectllm_core::CallContext,
                $req: connectllm_core::RawHttpRequest,
            ) -> connectllm_core::BoxFuture<
                'a,
                Result<connectllm_core::RawHttpResponse, connectllm_core::LlmError>,
            > {
                let $adapter = self;
                let (endpoint, req) = $route;
                Box::pin(async move {
                    connectllm_core::RawTransport::send_raw(&endpoint, ctx, req).await
                })
            }

            fn send_raw_stream<'a>(
                &'a self,
                ctx: &'a connectllm_core::CallContext,
                $req: connectllm_core::RawHttpRequest,
            ) -> connectllm_core::BoxFuture<
                'a,
                Result<connectllm_core::RawHttpStreamResponse, connectllm_core::LlmError>,
            > {
                let $adapter = self;
                let (endpoint, req) = $route;
                Box::pin(async move {
                    connectllm_core::RawTransport::send_raw_stream(&endpoint, ctx, req).await
                })
            }
        }
    };
}
pub(crate) use forward_raw_transport;

/// A [`RawTransport`] bound to one provider's base URL and [`AuthSigner`].
///
/// Raw requests carry a path relative to `base_url`. The path must start with `/` and may not
/// contain `//`, `://`, `..`, `@`, dot segments (literal or percent-encoded), whitespace or
/// control characters, and the joined URL must stay under `base_url`. Requests may not set
/// `host`, `authorization`, `x-api-key`, `x-goog-api-key`, `proxy-authorization`, `cookie` or
/// any `x-amz-*` header; the signer owns those.
#[derive(Clone)]
pub struct RawHttpEndpoint {
    /// Endpoint id used to label errors.
    pub endpoint_id: String,
    /// Base URL that relative paths are appended to.
    pub base_url: String,
    /// Transport the requests go through.
    pub transport: HttpTransport,
    /// Signer that adds credentials; its host policy must allow `base_url`'s host.
    pub signer: Arc<dyn AuthSigner>,
}

impl RawHttpEndpoint {
    fn prepare_raw_request(&self, req: &RawHttpRequest) -> Result<String, LlmError> {
        validate_relative_path(&req.relative_path)?;
        for (name, _) in &req.headers {
            let lower = name.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "host"
                    | "authorization"
                    | "x-api-key"
                    | "x-goog-api-key"
                    | "proxy-authorization"
                    | "cookie"
            ) || lower.starts_with("x-amz-")
            {
                return Err(LlmError::InvalidRequest {
                    message: format!(
                        "header `{name}` is managed exclusively by AuthSigner and cannot be injected via RawTransport"
                    ),
                    provenance: Box::new(ErrorProvenance::for_endpoint(self.endpoint_id.clone())),
                });
            }
        }
        HttpTransport::join_endpoint_url(&self.base_url, &req.relative_path)
    }
}

impl RawTransport for RawHttpEndpoint {
    fn send_raw<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpResponse, LlmError>> {
        Box::pin(async move {
            let full_url = self.prepare_raw_request(&req)?;
            let body_vec = req.body;

            let mut resp = self
                .transport
                .execute_once(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &full_url,
                    req.method.clone(),
                    &req.headers,
                    body_vec.clone(),
                    false,
                )
                .await?;

            if should_refresh_auth(&resp) {
                resp = self
                    .transport
                    .execute_once(
                        ctx,
                        self.signer.as_ref(),
                        &self.endpoint_id,
                        None,
                        &full_url,
                        req.method,
                        &req.headers,
                        body_vec,
                        true,
                    )
                    .await?;
            }

            let status_code = resp.status();
            let status = status_code.as_u16();
            let headers = resp
                .headers()
                .iter()
                .filter_map(|(k, v)| {
                    v.to_str()
                        .ok()
                        .map(|val| (k.as_str().to_string(), val.to_string()))
                })
                .collect();
            let body = self
                .transport
                .read_bounded_body(ctx, resp, &self.endpoint_id, None, status_code)
                .await?;

            Ok(RawHttpResponse {
                status,
                headers,
                body,
            })
        })
    }

    fn send_raw_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RawHttpRequest,
    ) -> BoxFuture<'a, Result<RawHttpStreamResponse, LlmError>> {
        Box::pin(async move {
            let full_url = self.prepare_raw_request(&req)?;
            let body_vec = req.body.map(|b| b.to_vec());
            let (status_code, resp_headers, stream) = self
                .transport
                .send_stream_passing_errors(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &full_url,
                    req.method,
                    &req.headers,
                    body_vec,
                )
                .await?;
            let headers = resp_headers
                .iter()
                .filter_map(|(k, v)| {
                    v.to_str()
                        .ok()
                        .map(|val| (k.as_str().to_string(), val.to_string()))
                })
                .collect();
            Ok(RawHttpStreamResponse {
                status: status_code.as_u16(),
                headers,
                stream,
            })
        })
    }
}

pub(crate) fn is_aws_expired_token_header(headers: &HeaderMap) -> bool {
    headers
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("expiredtoken"))
}

fn should_refresh_auth(resp: &reqwest::Response) -> bool {
    resp.status() == StatusCode::UNAUTHORIZED
        || (resp.status() == StatusCode::FORBIDDEN && is_aws_expired_token_header(resp.headers()))
}

pub(crate) fn extract_request_id(headers: &HeaderMap) -> Option<String> {
    for key in [
        "x-request-id",
        "request-id",
        "x-goog-request-id",
        "x-amzn-requestid",
    ] {
        if let Some(val) = headers.get(key).and_then(|v| v.to_str().ok()) {
            return Some(val.to_string());
        }
    }
    None
}

/// The longest wait a rate-limit reset time is reported as: a day, since daily limits reset
/// hours away.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
const MAX_RATE_LIMIT_RESET_MS: u64 = 86_400_000;

/// Reads the rate-limit state a provider reports in its response headers: Anthropic's
/// `anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-{limit,remaining,reset}`
/// and the `x-ratelimit-{limit,remaining,reset}-{requests,tokens}` headers of OpenAI and
/// compatible endpoints. `None` when the response carried none.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
pub(crate) fn extract_rate_limits(headers: &HeaderMap) -> Option<connectllm_core::RateLimits> {
    use connectllm_core::{RateLimitWindow, RateLimits};
    let get = |name: String| {
        headers
            .get(name.as_str())
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
    };
    let count = |name: String| get(name).and_then(|v| v.parse::<u64>().ok());
    let now = std::time::SystemTime::now();
    let anthropic = |bucket: &str| {
        let mut window = RateLimitWindow::default();
        window.limit = count(format!("anthropic-ratelimit-{bucket}-limit"));
        window.remaining = count(format!("anthropic-ratelimit-{bucket}-remaining"));
        window.resets_in_ms = get(format!("anthropic-ratelimit-{bucket}-reset"))
            .and_then(|v| parse_rfc3339_wait(v, now));
        (!window.is_empty()).then_some(window)
    };
    let openai = |bucket: &str| {
        let mut window = RateLimitWindow::default();
        window.limit = count(format!("x-ratelimit-limit-{bucket}"));
        window.remaining = count(format!("x-ratelimit-remaining-{bucket}"));
        window.resets_in_ms =
            get(format!("x-ratelimit-reset-{bucket}")).and_then(parse_compact_duration_ms);
        (!window.is_empty()).then_some(window)
    };
    let mut limits = RateLimits::default();
    limits.requests = anthropic("requests").or_else(|| openai("requests"));
    limits.tokens = anthropic("tokens").or_else(|| openai("tokens"));
    limits.input_tokens = anthropic("input-tokens");
    limits.output_tokens = anthropic("output-tokens");
    (!limits.is_empty()).then_some(limits)
}

/// Milliseconds from `now` until an RFC 3339 timestamp (`2026-12-17T20:00:00Z`, fractional
/// seconds and `+hh:mm` offsets allowed); zero for a time already past. `None` when the text
/// is not a timestamp. Clamped to [`MAX_RATE_LIMIT_RESET_MS`].
#[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
fn parse_rfc3339_wait(text: &str, now: std::time::SystemTime) -> Option<u64> {
    let (date, rest) = text.split_once(['T', 't', ' '])?;
    let mut ymd = date.splitn(3, '-');
    let year: i64 = ymd.next()?.parse().ok()?;
    let month: i64 = ymd.next()?.parse().ok()?;
    let day: i64 = ymd.next()?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let split = rest.find(['Z', 'z', '+', '-'])?;
    let (clock, zone) = rest.split_at(split);
    let mut hms = clock.splitn(3, ':');
    let hour: i64 = hms.next()?.parse().ok()?;
    let minute: i64 = hms.next()?.parse().ok()?;
    let seconds: f64 = hms.next()?.parse().ok()?;
    if !(0..24).contains(&hour) || !(0..60).contains(&minute) || !(0.0..61.0).contains(&seconds) {
        return None;
    }
    let offset_secs: i64 = match zone {
        "Z" | "z" => 0,
        _ => {
            let sign = if zone.starts_with('-') { -1 } else { 1 };
            let (h, m) = zone[1..].split_once(':')?;
            sign * (h.parse::<i64>().ok()? * 3600 + m.parse::<i64>().ok()? * 60)
        }
    };
    // Days since 1970-01-01 of a proleptic Gregorian date (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let target_ms =
        (((days * 24 + hour) * 60 + minute) * 60 - offset_secs) as f64 * 1000.0 + seconds * 1000.0;
    let now_ms = now
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs_f64()
        * 1000.0;
    let wait = (target_ms - now_ms).max(0.0);
    Some((wait as u64).min(MAX_RATE_LIMIT_RESET_MS))
}

/// Milliseconds in a compact duration such as `20ms`, `1s`, `6m0s` or `1h2m3.5s`, as OpenAI
/// sends in `x-ratelimit-reset-*`. A bare number counts as seconds. `None` when it is neither.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
fn parse_compact_duration_ms(text: &str) -> Option<u64> {
    if text.is_empty() {
        return None;
    }
    if let Ok(secs) = text.parse::<f64>() {
        if secs.is_nan() || secs < 0.0 {
            return None;
        }
        return Some(((secs * 1000.0) as u64).min(MAX_RATE_LIMIT_RESET_MS));
    }
    let mut total_ms = 0.0_f64;
    let mut rest = text;
    while !rest.is_empty() {
        let digits = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let value: f64 = rest[..digits].parse().ok()?;
        rest = &rest[digits..];
        let (factor, used) = if rest.starts_with("ms") {
            (1.0, 2)
        } else if rest.starts_with('h') {
            (3_600_000.0, 1)
        } else if rest.starts_with('m') {
            (60_000.0, 1)
        } else if rest.starts_with('s') {
            (1_000.0, 1)
        } else {
            return None;
        };
        total_ms += value * factor;
        rest = &rest[used..];
    }
    if !total_ms.is_finite() || total_ms < 0.0 {
        return None;
    }
    Some((total_ms as u64).min(MAX_RATE_LIMIT_RESET_MS))
}

/// Upper bound applied to any upstream retry hint. Larger values are clamped to it; the retry
/// layer then refuses to wait that long when it exceeds its own `max_backoff`.
pub(crate) const MAX_RETRY_AFTER: Duration = Duration::from_secs(3_600);

/// Parses `retry-after-ms` (milliseconds) or `retry-after` (delta seconds, fractional allowed,
/// or an HTTP-date). Never panics: negative, non-finite or unparseable values are ignored and
/// large values are clamped to [`MAX_RETRY_AFTER`].
pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    if let Some(ms) = headers
        .get("retry-after-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
    {
        return Some(Duration::from_millis(ms).min(MAX_RETRY_AFTER));
    }
    let raw = headers.get("retry-after")?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<f64>() {
        return parse_delay_secs(secs);
    }
    let at = httpdate::parse_http_date(raw).ok()?;
    let wait = at
        .duration_since(std::time::SystemTime::now())
        .unwrap_or(Duration::ZERO);
    Some(wait.min(MAX_RETRY_AFTER))
}

fn parse_delay_secs(secs: f64) -> Option<Duration> {
    if secs.is_nan() || secs < 0.0 {
        return None;
    }
    Some(
        Duration::try_from_secs_f64(secs)
            .unwrap_or(MAX_RETRY_AFTER)
            .min(MAX_RETRY_AFTER),
    )
}

/// Reads a `google.rpc.RetryInfo` hint (`error.details[].retryDelay`, e.g. `"30s"` or
/// `"1.5s"`) from a Gemini or Vertex error body.
fn parse_body_retry_delay(body: &Value) -> Option<Duration> {
    body.get("error")
        .and_then(|e| e.get("details"))
        .and_then(Value::as_array)?
        .iter()
        .filter(|d| {
            d.get("@type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.ends_with("google.rpc.RetryInfo"))
        })
        .find_map(|d| {
            let raw = d.get("retryDelay")?.as_str()?.trim();
            parse_delay_secs(raw.strip_suffix('s')?.parse::<f64>().ok()?)
        })
}

fn redact_header_values(out: &mut String, header_prefix_lower: &str) {
    let mut search_from = 0usize;
    while search_from < out.len() {
        let lower_slice = out[search_from..].to_ascii_lowercase();
        let Some(rel) = lower_slice.find(header_prefix_lower) else {
            break;
        };
        let mut start = search_from + rel + header_prefix_lower.len();
        while start < out.len() {
            let Some(ch) = out[start..].chars().next() else {
                break;
            };
            if ch == ' ' || ch == '\t' {
                start += ch.len_utf8();
            } else {
                break;
            }
        }
        if out
            .get(start..start + 7)
            .is_some_and(|s| s.eq_ignore_ascii_case("bearer "))
        {
            start += 7;
            while start < out.len() {
                let Some(ch) = out[start..].chars().next() else {
                    break;
                };
                if ch == ' ' || ch == '\t' {
                    start += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
        let end = out[start..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ';'))
            .map(|r| start + r)
            .unwrap_or(out.len());
        if end > start {
            out.replace_range(start..end, "[REDACTED]");
            search_from = start + "[REDACTED]".len();
        } else {
            search_from = start + out[start..].chars().next().map_or(1, char::len_utf8);
        }
    }
}

pub(crate) fn redact_secrets(raw: &str) -> String {
    let mut out: String = raw.chars().take(8192).collect();
    for header in ["authorization:", "x-api-key:", "x-goog-api-key:"] {
        redact_header_values(&mut out, header);
    }
    for prefix in [
        "sk-",
        "Bearer ",
        "bearer ",
        "AIza",
        "AKIA",
        "ASIA",
        "ghp_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
        "ya29.",
        "eyJ",
        "-----BEGIN ",
    ] {
        let mut search_from = 0usize;
        while search_from < out.len() {
            let Some(rel) = out[search_from..].find(prefix) else {
                break;
            };
            let idx = search_from + rel;
            let start = idx + prefix.len();
            let end = if prefix == "-----BEGIN " {
                out[start..]
                    .find(['"', '\'', ',', '}', ';', '\r', '\n'])
                    .map(|r| start + r)
                    .unwrap_or(out.len())
            } else {
                out[start..]
                    .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ';'))
                    .map(|r| start + r)
                    .unwrap_or(out.len())
            };
            if end > start {
                out.replace_range(start..end, "[REDACTED]");
                search_from = start + "[REDACTED]".len();
            } else {
                search_from = start + out[start..].chars().next().map_or(1, char::len_utf8);
            }
        }
    }
    if out.len() > 512 {
        let mut cut = 512;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push_str("...[truncated]");
    }
    out
}

pub(crate) fn classify_http_error(
    status: StatusCode,
    headers: &HeaderMap,
    body: &[u8],
    endpoint: &str,
    model: Option<&str>,
) -> LlmError {
    let body_text = String::from_utf8_lossy(body);
    let redacted = redact_secrets(&body_text);
    let mut request_id = extract_request_id(headers);

    let parsed_body = serde_json::from_slice::<Value>(body).ok();
    let body_retry_delay = parsed_body.as_ref().and_then(parse_body_retry_delay);
    let (parsed_msg, parsed_code, parsed_type, parsed_req_id) = parsed_body
        .as_ref()
        .map(|val| {
            let err_obj = val.get("error").unwrap_or(val);
            let msg = err_obj
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string);
            let code = err_obj
                .get("code")
                .and_then(Value::as_str)
                .or_else(|| err_obj.get("status").and_then(Value::as_str))
                .map(str::to_string);
            let kind = err_obj
                .get("type")
                .and_then(Value::as_str)
                .map(str::to_string);
            let body_req_id = val
                .get("request_id")
                .and_then(Value::as_str)
                .map(str::to_string);
            (msg, code, kind, body_req_id)
        })
        .unwrap_or((None, None, None, None));
    if request_id.is_none() {
        request_id = parsed_req_id;
    }

    let message = parsed_msg
        .map(|m| redact_secrets(&m))
        .unwrap_or_else(|| format!("HTTP {} from {endpoint}: {redacted}", status.as_u16()));
    let aws_errortype = headers
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(':').next().unwrap_or(s).trim().to_string())
        .filter(|s| !s.is_empty());
    let code_or_type = parsed_code
        .clone()
        .or(parsed_type.clone())
        .or(aws_errortype);
    let lower_all = format!(
        "{} {} {}",
        message.to_ascii_lowercase(),
        code_or_type.as_deref().unwrap_or("").to_ascii_lowercase(),
        redacted.to_ascii_lowercase()
    );

    let mut provenance = ErrorProvenance::default();
    provenance.endpoint = Some(endpoint.to_string());
    provenance.model = model.map(str::to_string);
    provenance.http_status = Some(status.as_u16());
    provenance.provider_request_id = request_id;
    provenance.provider_code = code_or_type.clone();
    provenance.redacted_body = Some(redacted);

    if status == StatusCode::UNAUTHORIZED
        || (status == StatusCode::FORBIDDEN
            && (is_aws_expired_token_header(headers)
                || lower_all.contains("expired")
                || lower_all.contains("expiredtoken")))
    {
        return LlmError::AuthExpired {
            message,
            provenance: Box::new(provenance.clone()),
        };
    }

    if let Some(aws_code) = code_or_type.as_deref() {
        let aws_lower = aws_code.to_ascii_lowercase();
        if aws_lower.contains("throttlingexception") {
            return LlmError::RateLimited {
                message,
                retry_after: parse_retry_after(headers),
                provenance: Box::new(provenance.clone()),
            };
        }
        if aws_lower.contains("servicequotaexceededexception") {
            return LlmError::QuotaExceeded {
                message,
                provenance: Box::new(provenance.clone()),
            };
        }
        if aws_lower.contains("modeltimeoutexception")
            || aws_lower.contains("modelnotreadyexception")
            || aws_lower.contains("serviceunavailableexception")
        {
            return LlmError::Transient {
                message,
                provenance: Box::new(provenance.clone()),
            };
        }
    }

    if status == StatusCode::FORBIDDEN {
        return LlmError::InvalidRequest {
            message,
            provenance: Box::new(provenance.clone()),
        };
    }

    if status == StatusCode::TOO_MANY_REQUESTS {
        // A RetryInfo hint means the limit resets on its own (Gemini sends "exceeded your
        // current quota" for per-minute limits too), so it is a rate limit, not a hard quota.
        if body_retry_delay.is_none()
            && (lower_all.contains("insufficient_quota")
                || lower_all.contains("exceeded your current quota")
                || lower_all.contains("billing"))
        {
            return LlmError::QuotaExceeded {
                message,
                provenance: Box::new(provenance.clone()),
            };
        }
        return LlmError::RateLimited {
            message,
            retry_after: parse_retry_after(headers).or(body_retry_delay),
            provenance: Box::new(provenance.clone()),
        };
    }

    // Server errors stay retryable whatever their body says: a 503 page that mentions
    // "safety" or "too long" is still an outage, not a verdict on the request.
    if status.is_server_error() || status == StatusCode::REQUEST_TIMEOUT {
        // Honour the provider's wait hint (Anthropic sends one with 529 overloaded).
        provenance.retry_after_ms =
            parse_retry_after(headers).map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        return LlmError::Transient {
            message,
            provenance: Box::new(provenance.clone()),
        };
    }

    if status == StatusCode::PAYLOAD_TOO_LARGE
        || (status.is_client_error() && is_context_overflow_text(&lower_all))
    {
        return LlmError::ContextOverflow {
            message,
            limit: None,
            requested: None,
            provenance: Box::new(provenance.clone()),
        };
    }

    // Anthropic's prefix check: "messages.1.content.0: Invalid `signature` in `thinking` block.
    // The block is bound to a different conversation. ...". Only that sentence is stable.
    if status == StatusCode::BAD_REQUEST
        && lower_all.contains("is bound to a different conversation")
    {
        let path = message
            .split_once(": ")
            .map(|(head, _)| head)
            .filter(|head| head.starts_with("messages.") && !head.contains(char::is_whitespace))
            .map(str::to_string);
        return LlmError::ThinkingBindingMismatch {
            message,
            path,
            provenance: Box::new(provenance.clone()),
        };
    }

    if status.is_client_error() && is_content_filter_text(&lower_all) {
        return LlmError::ContentFiltered {
            message,
            provenance: Box::new(provenance.clone()),
        };
    }

    if status.is_client_error() {
        return LlmError::InvalidRequest {
            message,
            provenance: Box::new(provenance.clone()),
        };
    }

    LlmError::Transient {
        message,
        provenance: Box::new(provenance.clone()),
    }
}

fn is_context_overflow_text(lower: &str) -> bool {
    [
        "request_too_large",
        "context_length_exceeded",
        "maximum context length",
        "prompt is too long",
        "exceeds the maximum number of tokens",
        // Anthropic: "input length and `max_tokens` exceed context limit: 197202 + 8192 > 200000"
        "exceed context limit",
        // Bedrock: "Input is too long for requested model."
        "input is too long",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn is_content_filter_text(lower: &str) -> bool {
    [
        "content_filter",
        "content_policy_violation",
        "content management policy",
        "responsibleaipolicyviolation",
        "rejected as a result of our safety system",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (k, v) in pairs {
            map.insert(*k, HeaderValue::from_str(v).unwrap());
        }
        map
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
    #[test]
    fn anthropic_rate_limit_headers_become_windows() {
        let soon = std::time::SystemTime::now() + Duration::from_secs(30);
        let secs = soon
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        // Format `secs` as RFC 3339 UTC by hand so the test needs no date crate.
        let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + i64::from(month <= 2);
        let stamp = format!(
            "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
            rem / 3_600,
            rem % 3_600 / 60,
            rem % 60
        );
        let limits = extract_rate_limits(&headers(&[
            ("anthropic-ratelimit-requests-limit", "50"),
            ("anthropic-ratelimit-requests-remaining", "49"),
            ("anthropic-ratelimit-requests-reset", &stamp),
            ("anthropic-ratelimit-output-tokens-limit", "8000"),
            ("anthropic-ratelimit-output-tokens-remaining", "7000"),
        ]))
        .expect("limits");
        let requests = limits.requests.expect("requests");
        assert_eq!((requests.limit, requests.remaining), (Some(50), Some(49)));
        let wait = requests.resets_in_ms.expect("reset");
        assert!((20_000..=31_000).contains(&wait), "{wait}");
        let output = limits.output_tokens.expect("output tokens");
        assert_eq!((output.limit, output.remaining), (Some(8_000), Some(7_000)));
        assert_eq!(output.resets_in_ms, None);
        assert!(limits.tokens.is_none() && limits.input_tokens.is_none());
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
    #[test]
    fn openai_rate_limit_headers_use_compact_durations() {
        let limits = extract_rate_limits(&headers(&[
            ("x-ratelimit-limit-requests", "60"),
            ("x-ratelimit-remaining-requests", "59"),
            ("x-ratelimit-reset-requests", "1s"),
            ("x-ratelimit-limit-tokens", "150000"),
            ("x-ratelimit-remaining-tokens", "149984"),
            ("x-ratelimit-reset-tokens", "6m0s"),
        ]))
        .expect("limits");
        assert_eq!(limits.requests.unwrap().resets_in_ms, Some(1_000));
        let tokens = limits.tokens.unwrap();
        assert_eq!(tokens.remaining, Some(149_984));
        assert_eq!(tokens.resets_in_ms, Some(360_000));
        assert_eq!(parse_compact_duration_ms("20ms"), Some(20));
        assert_eq!(parse_compact_duration_ms("1h2m3.5s"), Some(3_723_500));
        assert_eq!(
            parse_compact_duration_ms("999h"),
            Some(MAX_RATE_LIMIT_RESET_MS)
        );
        assert_eq!(parse_compact_duration_ms("-1"), None);
        assert_eq!(parse_compact_duration_ms("2"), Some(2_000));
        assert_eq!(parse_compact_duration_ms("soon"), None);
        assert_eq!(parse_compact_duration_ms("5x"), None);
        assert_eq!(parse_compact_duration_ms(""), None);
    }

    #[cfg(any(feature = "openai", feature = "anthropic", feature = "local"))]
    #[test]
    fn no_rate_limit_headers_means_no_limits_and_bad_values_are_ignored() {
        assert!(extract_rate_limits(&headers(&[("content-type", "x")])).is_none());
        assert!(
            extract_rate_limits(&headers(&[("anthropic-ratelimit-requests-limit", "lots")]))
                .is_none()
        );
        let now = std::time::SystemTime::now();
        for bad in [
            "",
            "tomorrow",
            "2026-13-01T00:00:00Z",
            "2026-12-17",
            "2026-12-17T25:00:00Z",
        ] {
            assert_eq!(parse_rfc3339_wait(bad, now), None, "{bad}");
        }
        // A time already past is no wait; one far out is clamped to a day.
        assert_eq!(parse_rfc3339_wait("2001-01-01T00:00:00Z", now), Some(0));
        assert_eq!(
            parse_rfc3339_wait("2999-01-01T00:00:00+00:00", now),
            Some(MAX_RATE_LIMIT_RESET_MS)
        );
        // An offset is honoured: 02:00+02:00 is midnight UTC.
        assert_eq!(
            parse_rfc3339_wait("2999-01-01T02:00:00+02:00", now),
            parse_rfc3339_wait("2999-01-01T00:00:00Z", now)
        );
    }

    #[test]
    fn retry_after_never_panics_and_clamps() {
        for raw in [
            "inf",
            "Infinity",
            "NaN",
            "1e30",
            "18446744073709551616",
            "-1",
            "-inf",
        ] {
            let got = parse_retry_after(&headers(&[("retry-after", raw)]));
            assert!(got.is_none_or(|d| d <= MAX_RETRY_AFTER), "{raw} -> {got:?}");
        }
        assert_eq!(
            parse_retry_after(&headers(&[("retry-after", "1e30")])),
            Some(MAX_RETRY_AFTER)
        );
        assert_eq!(parse_retry_after(&headers(&[("retry-after", "NaN")])), None);
        assert_eq!(
            parse_retry_after(&headers(&[("retry-after", "1.5")])),
            Some(Duration::from_millis(1_500))
        );
        assert_eq!(
            parse_retry_after(&headers(&[("retry-after-ms", "18446744073709551615")])),
            Some(MAX_RETRY_AFTER)
        );
    }

    #[test]
    fn retry_after_parses_http_date() {
        let future = std::time::SystemTime::now() + Duration::from_secs(120);
        let raw = httpdate::fmt_http_date(future);
        let got = parse_retry_after(&headers(&[("retry-after", &raw)])).unwrap();
        assert!(got > Duration::from_secs(100) && got <= Duration::from_secs(120));

        let past = httpdate::fmt_http_date(std::time::SystemTime::UNIX_EPOCH);
        assert_eq!(
            parse_retry_after(&headers(&[("retry-after", &past)])),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn dot_segments_are_detected_when_percent_encoded() {
        for bad in [
            "/v1/../admin",
            "/v1/%2e%2e/admin",
            "/v1/%2E%2E/admin",
            "/v1/.%2e/admin",
            "/v1/%2e/admin",
            "/v1/..%2Fadmin",
            "/v1/..%5Cadmin",
        ] {
            assert!(has_dot_segment(bad), "{bad}");
        }
        for good in [
            "/v1/models/gemini-2.5:generate",
            "/model/arn%3Aaws%2Fprofile/converse",
            "/v1/a..b",
        ] {
            assert!(!has_dot_segment(good), "{good}");
        }
    }

    #[test]
    fn join_endpoint_url_stays_under_base_path() {
        let base = "https://api.example.com/v1beta/";
        assert_eq!(
            HttpTransport::join_endpoint_url(base, "/models/x:generateContent").unwrap(),
            "https://api.example.com/v1beta/models/x:generateContent"
        );
        for bad in [
            "/models/%2e%2e/%2E%2E/admin",
            "/.%2e/x",
            "/%2e%2e",
            "models",
            "/a b",
        ] {
            assert!(
                HttpTransport::join_endpoint_url(base, bad).is_err(),
                "{bad}"
            );
        }
    }

    fn classify(status: u16, body: &str) -> LlmError {
        classify_http_error(
            StatusCode::from_u16(status).unwrap(),
            &HeaderMap::new(),
            body.as_bytes(),
            "ep",
            Some("m"),
        )
    }

    #[test]
    fn server_errors_mentioning_safety_stay_retryable() {
        let err = classify(
            503,
            r#"{"error":{"message":"safety service blocked by maintenance"}}"#,
        );
        assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
        let err = classify(500, "upstream prompt is too long to log; blocked by proxy");
        assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
        // A 400 that merely mentions safety is a plain invalid request.
        let err = classify(
            400,
            r#"{"error":{"message":"safety_settings must be a list"}}"#,
        );
        assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
        let err = classify(
            400,
            r#"{"error":{"code":"content_filter","message":"filtered"}}"#,
        );
        assert!(matches!(err, LlmError::ContentFiltered { .. }), "{err:?}");
    }

    #[test]
    fn a_failed_prefix_check_is_its_own_error_with_the_block_path() {
        let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\"."}}"#;
        let err = classify(400, body);
        let LlmError::ThinkingBindingMismatch {
            path, provenance, ..
        } = &err
        else {
            panic!("{err:?}");
        };
        assert_eq!(path.as_deref(), Some("messages.1.content.0"));
        assert_eq!(provenance.http_status, Some(400));
        assert_eq!(
            err.disposition(),
            connectllm_core::ErrorDisposition::HaltPipeline
        );
        // No path in the message, and a header-missing variant of it.
        let err = classify(
            400,
            r#"{"error":{"message":"Invalid `signature` in `thinking` block. The block is bound to a different conversation. That setting requires the `thinking-binding-controls-2026-08-01` value in the `anthropic-beta` header."}}"#,
        );
        assert!(
            matches!(err, LlmError::ThinkingBindingMismatch { path: None, .. }),
            "{err:?}"
        );
        // Another 400 about a signature stays a plain invalid request.
        let err = classify(
            400,
            r#"{"error":{"message":"messages.1.content.0: Invalid `signature` in `thinking` block"}}"#,
        );
        assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    }

    #[test]
    fn server_errors_honour_retry_after() {
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", "7".parse().unwrap());
        for status in [529, 503] {
            let err = classify_http_error(
                StatusCode::from_u16(status).unwrap(),
                &headers,
                br#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
                "ep",
                Some("m"),
            );
            assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
            assert_eq!(
                err.disposition(),
                connectllm_core::ErrorDisposition::RetryAfter(Some(Duration::from_secs(7))),
                "{status}"
            );
        }
        // Without the header the retry policy picks the delay.
        assert_eq!(
            classify(529, "overloaded").disposition(),
            connectllm_core::ErrorDisposition::RetryAfter(None)
        );
    }

    #[test]
    fn anthropic_and_bedrock_context_messages_are_overflow() {
        let err = classify(
            400,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"input length and `max_tokens` exceed context limit: 197202 + 8192 > 200000, decrease input length or `max_tokens` and try again"}}"#,
        );
        assert!(matches!(err, LlmError::ContextOverflow { .. }), "{err:?}");
        let err = classify(
            400,
            r#"{"message":"Input is too long for requested model."}"#,
        );
        assert!(matches!(err, LlmError::ContextOverflow { .. }), "{err:?}");
    }

    #[test]
    fn gemini_retry_info_becomes_retry_hint() {
        let body = r#"{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure"},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"37s"}]}}"#;
        match classify(429, body) {
            LlmError::RateLimited { retry_after, .. } => {
                assert_eq!(retry_after, Some(Duration::from_secs(37)));
            }
            other => panic!("expected RateLimited, got {other:?}"),
        }
        // Without a RetryInfo hint the quota message is still a hard quota.
        let body = r#"{"error":{"code":429,"message":"You exceeded your current quota","status":"RESOURCE_EXHAUSTED"}}"#;
        assert!(matches!(
            classify(429, body),
            LlmError::QuotaExceeded { .. }
        ));
    }

    #[tokio::test]
    async fn execute_rejects_encoded_dot_segments_in_full_urls() {
        let transport = HttpTransport::new(TransportConfig::default()).unwrap();
        let signer = crate::auth::NoAuthSigner::localhost();
        let ctx = CallContext::pinned("local", "m");
        for url in [
            "http://127.0.0.1:9/v1/%2e%2e/admin",
            "http://127.0.0.1:9/v1/%2E%2E/admin",
            "http://127.0.0.1:9/v1/.%2e/admin",
        ] {
            let err = transport
                .send_json(&ctx, &signer, "local", None, url, Method::GET, &[], None)
                .await
                .unwrap_err();
            assert!(
                matches!(err, LlmError::InvalidRequest { .. }),
                "{url}: {err:?}"
            );
        }
    }

    /// Serves one chunked response that sends `chunks` pieces `gap` apart.
    async fn slow_chunked_server(chunks: usize, gap: Duration) -> std::net::SocketAddr {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = sock.read(&mut buf).await;
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
            sock.write_all(head.as_bytes()).await.unwrap();
            for _ in 0..chunks {
                tokio::time::sleep(gap).await;
                if sock.write_all(b"6\r\ndata:\n\r\n").await.is_err() {
                    return;
                }
            }
            let _ = sock.write_all(b"0\r\n\r\n").await;
        });
        addr
    }

    #[tokio::test]
    async fn streams_may_outlive_the_request_timeout_while_chunks_arrive() {
        let addr = slow_chunked_server(6, Duration::from_millis(200)).await;
        let transport = HttpTransport::new(TransportConfig {
            request_timeout: Duration::from_millis(500),
            ..Default::default()
        })
        .unwrap();
        let signer = crate::auth::NoAuthSigner::localhost();
        let ctx = CallContext::pinned("local", "m");
        let url = format!("http://{addr}/v1/stream");
        let (_, _, mut body) = transport
            .send_stream(
                &ctx,
                &signer,
                "local",
                None,
                &url,
                Method::POST,
                &[],
                Some(b"{}".to_vec()),
            )
            .await
            .unwrap();
        let mut received = 0usize;
        while let Some(chunk) = body.next().await {
            received += chunk.expect("an active stream must not time out").len();
        }
        // 1.2s of streaming against a 0.5s limit: every chunk arrives.
        assert_eq!(received, 6 * 6);
    }

    #[tokio::test]
    async fn a_stream_past_max_stream_bytes_fails_with_a_clear_error() {
        let addr = slow_chunked_server(6, Duration::from_millis(1)).await;
        let transport = HttpTransport::new(TransportConfig {
            max_stream_bytes: 20,
            ..Default::default()
        })
        .unwrap();
        let signer = crate::auth::NoAuthSigner::localhost();
        let ctx = CallContext::pinned("local", "m");
        let url = format!("http://{addr}/v1/stream");
        let (_, _, mut body) = transport
            .send_stream(&ctx, &signer, "local", None, &url, Method::POST, &[], None)
            .await
            .unwrap();
        let mut received = 0usize;
        let mut failure = None;
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(bytes) => received += bytes.len(),
                Err(err) => failure = Some(err),
            }
        }
        // Three 6-byte chunks fit in 20 bytes; the fourth passes the cap and ends the stream.
        assert_eq!(received, 18);
        let err = failure.expect("the stream must fail past the cap");
        assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
        assert!(err.to_string().contains("max_stream_bytes"), "{err}");
    }

    #[tokio::test]
    async fn unary_requests_still_have_an_overall_deadline() {
        let addr = slow_chunked_server(6, Duration::from_millis(200)).await;
        let transport = HttpTransport::new(TransportConfig {
            request_timeout: Duration::from_millis(500),
            ..Default::default()
        })
        .unwrap();
        let signer = crate::auth::NoAuthSigner::localhost();
        let ctx = CallContext::pinned("local", "m");
        let url = format!("http://{addr}/v1/unary");
        let err = transport
            .send_json(&ctx, &signer, "local", None, &url, Method::GET, &[], None)
            .await
            .unwrap_err();
        assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
    }

    #[test]
    fn local_network_hosts_are_recognised() {
        for url in [
            "http://127.0.0.1:1234/v1",
            "http://localhost:11434/api",
            "http://192.168.1.20:1234/v1",
            "http://10.0.0.5/x",
            "http://172.16.3.4/x",
            "http://[::1]:8080/x",
            "http://[fd12:3456::1]/x",
        ] {
            assert!(is_local_network_url(url), "{url}");
        }
        for url in [
            "https://api.openai.com/v1",
            "http://8.8.8.8/x",
            "http://172.32.0.1/x",
            "http://169.254.169.254/x",
            "http://lmstudio.local:1234/x",
            "not a url",
        ] {
            assert!(!is_local_network_url(url), "{url}");
        }
    }

    #[tokio::test]
    async fn loopback_requests_bypass_the_environment_proxy_but_others_use_it() {
        // 127.0.0.1:1 refuses connections: a request sent through it fails.
        let transport = HttpTransport::build_with(
            TransportConfig {
                request_timeout: Duration::from_secs(5),
                ..Default::default()
            },
            true,
            Some("http://127.0.0.1:1"),
        )
        .unwrap();
        let addr = slow_chunked_server(1, Duration::from_millis(1)).await;
        let signer = crate::auth::NoAuthSigner::localhost();
        let ctx = CallContext::pinned("local", "m");
        let url = format!("http://{addr}/v1/stream");
        let direct = transport
            .send_stream(&ctx, &signer, "local", None, &url, Method::POST, &[], None)
            .await;
        assert!(
            direct.is_ok(),
            "a loopback request must not go through the proxy"
        );

        // A client that has no direct route proves the proxy would have been used.
        let mut proxied = transport.clone();
        proxied.direct = None;
        let err = proxied
            .send_stream(&ctx, &signer, "local", None, &url, Method::POST, &[], None)
            .await;
        assert!(err.is_err(), "the same request through the proxy must fail");
    }

    #[test]
    fn proxy_free_transport_builds_even_with_proxy_configured() {
        let cfg = TransportConfig {
            proxy_url: Some("http://proxy.invalid:3128".into()),
            ..Default::default()
        };
        assert!(HttpTransport::without_proxy(cfg).is_ok());
    }
}
