use crate::dialects::IngressDialect;
use crate::ledger::LedgerError;
use axum::body::Body;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use connectllm_core::LlmError;
use serde_json::{Value, json};
use std::time::Duration;

/// Errors the gateway returns to its clients, each with the HTTP status given by
/// [`status`](Self::status).
///
/// The response body has the error shape of the API the route speaks, so each official SDK
/// parses it: OpenAI routes get `{"error": {"message", "type", "param", "code"}}`, Anthropic
/// routes (`/v1/messages*`) get `{"type": "error", "error": {"type", "message"}}` and Gemini
/// routes (`/v1beta/*`) get `{"error": {"code", "message", "status"}}`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GatewayError {
    /// No virtual key was presented, or it is unknown or disabled (401).
    #[error("missing or invalid virtual API key")]
    Unauthorized,
    /// Policy refuses the request: a model or endpoint allowlist, the local or ZDR requirement,
    /// the PII policy, an unpriced model on a budgeted key, a non-loopback `Host` on a keyless
    /// gateway, or an admin-only route (403).
    #[error("{0}")]
    Forbidden(String),
    /// The request body or parameters are malformed (400).
    #[error("{0}")]
    BadRequest(String),
    /// The path does not name a route the gateway serves (404).
    #[error("{0}")]
    NotFound(String),
    /// The request body is larger than [`ServerLimits::max_body_bytes`](crate::ServerLimits)
    /// (413).
    #[error("request body exceeds the {limit}-byte limit")]
    PayloadTooLarge {
        /// The configured limit, in bytes.
        limit: usize,
    },
    /// The body did not arrive within the body read timeout (408).
    #[error("request body was not received within {0:?}")]
    BodyTimeout(Duration),
    /// A keyless gateway received a POST without `Content-Type: application/json` (415).
    #[error("{0}")]
    UnsupportedMediaType(String),
    /// The key's RPM, TPM or concurrency limit is reached (429, with `Retry-After`).
    #[error("{message}")]
    RateLimited {
        /// Which limit was reached.
        message: String,
        /// Seconds until the key can be admitted again, sent as `Retry-After`.
        retry_after_secs: u64,
    },
    /// The request alone needs more tokens than the key's TPM limit allows in a whole window,
    /// so no retry can succeed (400).
    #[error("{0}")]
    TokenLimitExceeded(String),
    /// The key's microdollar budget cannot cover the request's estimated cost (429 with
    /// `x-should-retry: false` and no `Retry-After`: retrying cannot help until the budget is
    /// raised).
    #[error("{0}")]
    BudgetExceeded(String),
    /// The gateway is serving its maximum number of concurrent requests (503, with
    /// `Retry-After: 1`).
    #[error("gateway is at its concurrent request limit; retry shortly")]
    Overloaded,
    /// The gateway is shutting down and cancelled the request (503, with `Retry-After: 1`).
    #[error("gateway is shutting down; retry on another instance")]
    ShuttingDown,
    /// No response headers within the request timeout (504).
    #[error("request did not complete within {0:?}")]
    Timeout(Duration),
    /// The engine or upstream provider failed; the status follows the [`LlmError`] kind (for
    /// example 429 for rate limits, 400 for invalid requests, 502 for transient failures and
    /// for credentials the upstream rejected).
    #[error(transparent)]
    Upstream(#[from] LlmError),
    /// A pass-through upstream returned a success status with a body that is not JSON (502).
    #[error("upstream protocol error: {0}")]
    UpstreamProtocol(String),
    /// The audit ledger could not record the request, so the gateway refused it (500, or 503
    /// with `Retry-After: 1` when the ledger is only busy).
    #[error("audit ledger error; the request was not recorded: {0}")]
    Ledger(#[from] LedgerError),
}

impl GatewayError {
    /// The HTTP status this error is returned with.
    pub fn status(&self) -> StatusCode {
        match self {
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::Forbidden(_) => StatusCode::FORBIDDEN,
            Self::BadRequest(_) | Self::TokenLimitExceeded(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::PayloadTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            Self::BodyTimeout(_) => StatusCode::REQUEST_TIMEOUT,
            Self::UnsupportedMediaType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::RateLimited { .. } | Self::BudgetExceeded(_) => StatusCode::TOO_MANY_REQUESTS,
            Self::Overloaded | Self::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
            Self::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
            Self::Upstream(err) => llm_error_status(err),
            Self::UpstreamProtocol(_) => StatusCode::BAD_GATEWAY,
            Self::Ledger(err) if err.is_busy() => StatusCode::SERVICE_UNAVAILABLE,
            Self::Ledger(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// A short, stable code for the error: the OpenAI `error.code` value and the OpenTelemetry
    /// `error.type` attribute.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::Unauthorized => "invalid_api_key",
            Self::Forbidden(_) => "permission_denied",
            Self::BadRequest(_) => "invalid_request",
            Self::TokenLimitExceeded(_) => "request_exceeds_tpm_limit",
            Self::NotFound(_) => "not_found",
            Self::PayloadTooLarge { .. } => "request_too_large",
            Self::BodyTimeout(_) => "request_body_timeout",
            Self::UnsupportedMediaType(_) => "unsupported_media_type",
            Self::RateLimited { .. } => "rate_limit_exceeded",
            Self::BudgetExceeded(_) => "insufficient_quota",
            Self::Overloaded => "gateway_overloaded",
            Self::ShuttingDown => "gateway_shutting_down",
            Self::Timeout(_) => "gateway_timeout",
            Self::Upstream(err) => llm_error_code(err),
            Self::UpstreamProtocol(_) => "upstream_protocol_error",
            Self::Ledger(err) if err.is_busy() => "ledger_busy",
            Self::Ledger(_) => "ledger_error",
        }
    }

    /// Seconds a client should wait before retrying, sent as `Retry-After`.
    fn retry_after_secs(&self) -> Option<u64> {
        match self {
            Self::RateLimited {
                retry_after_secs, ..
            } => Some((*retry_after_secs).max(1)),
            Self::Overloaded | Self::ShuttingDown => Some(1),
            Self::Ledger(err) if err.is_busy() => Some(1),
            Self::Upstream(LlmError::RateLimited { retry_after, .. }) => Some(
                retry_after
                    .map(|d| d.as_secs() + u64::from(d.subsec_nanos() > 0))
                    .unwrap_or(1)
                    .max(1),
            ),
            Self::Upstream(LlmError::LocalResourceExhausted { .. }) => Some(1),
            _ => None,
        }
    }

    /// Whether the official OpenAI and Anthropic SDKs should retry, sent as `x-should-retry`
    /// when a retry cannot help even though the status alone would invite one.
    fn should_retry(&self) -> Option<bool> {
        match self {
            Self::BudgetExceeded(_)
            | Self::Upstream(
                LlmError::QuotaExceeded { .. }
                | LlmError::AuthExpired { .. }
                | LlmError::UnsupportedCapability { .. },
            ) => Some(false),
            _ => None,
        }
    }

    /// The parts of the error every dialect's body is built from.
    pub(crate) fn shape(&self) -> ErrorShape {
        let message = match self {
            Self::Upstream(LlmError::AuthExpired {
                message,
                provenance,
            }) => format!(
                "the upstream provider{} rejected the gateway's credentials ({message}); your gateway key was accepted",
                provenance
                    .endpoint
                    .as_deref()
                    .map(|e| format!(" for endpoint `{e}`"))
                    .unwrap_or_default()
            ),
            other => other.to_string(),
        };
        ErrorShape {
            status: self.status(),
            message,
            code: self.code(),
            openai_type: match self {
                Self::RateLimited { .. } | Self::Upstream(LlmError::RateLimited { .. }) => {
                    "rate_limit_error"
                }
                Self::BudgetExceeded(_) | Self::Upstream(LlmError::QuotaExceeded { .. }) => {
                    "insufficient_quota"
                }
                other if other.status().is_server_error() => "server_error",
                _ => "invalid_request_error",
            },
            retry_after_secs: self.retry_after_secs(),
        }
    }

    /// The error as a response whose body has `dialect`'s error shape.
    pub(crate) fn into_dialect_response(self, dialect: ErrorDialect) -> Response {
        let shape = self.shape();
        // Load shedding and shutdown are expected; they show in metrics, not error logs.
        let shed =
            shape.status == StatusCode::SERVICE_UNAVAILABLE && shape.retry_after_secs.is_some();
        if shape.status.is_server_error() && !shed {
            tracing::error!(status = shape.status.as_u16(), error = %self, "gateway request failed");
        }
        let mut resp = Response::new(Body::from(shape.body(dialect).to_string()));
        *resp.status_mut() = shape.status;
        let headers = resp.headers_mut();
        headers.insert(
            http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        if let Some(secs) = shape.retry_after_secs {
            headers.insert(http::header::RETRY_AFTER, HeaderValue::from(secs));
        }
        if let Some(retry) = self.should_retry() {
            headers.insert(
                "x-should-retry",
                HeaderValue::from_static(if retry { "true" } else { "false" }),
            );
        }
        resp.extensions_mut().insert(shape);
        resp
    }
}

fn llm_error_status(err: &LlmError) -> StatusCode {
    match err {
        // The gateway's own credentials for the upstream failed, not the caller's key: a 401
        // would make clients blame (and rotate) their gateway key.
        LlmError::AuthExpired { .. } => StatusCode::BAD_GATEWAY,
        LlmError::RateLimited { .. } | LlmError::QuotaExceeded { .. } => {
            StatusCode::TOO_MANY_REQUESTS
        }
        LlmError::ContentFiltered { .. } => StatusCode::FORBIDDEN,
        LlmError::InvalidRequest { .. }
        | LlmError::ThinkingBindingMismatch { .. }
        | LlmError::ContextOverflow { .. } => StatusCode::BAD_REQUEST,
        LlmError::UnsupportedCapability { .. } => StatusCode::NOT_IMPLEMENTED,
        LlmError::LocalResourceExhausted { .. } => StatusCode::SERVICE_UNAVAILABLE,
        LlmError::Transient { .. } => StatusCode::BAD_GATEWAY,
        LlmError::Cancelled => StatusCode::REQUEST_TIMEOUT,
        _ => StatusCode::BAD_GATEWAY,
    }
}

fn llm_error_code(err: &LlmError) -> &'static str {
    match err {
        LlmError::AuthExpired { .. } => "upstream_auth_failed",
        LlmError::RateLimited { .. } => "upstream_rate_limited",
        // The engine's own budget guard refused the call; the provider was never asked.
        err @ LlmError::QuotaExceeded { .. } if err.is_budget_refusal() => "budget_exceeded",
        LlmError::QuotaExceeded { .. } => "upstream_quota_exceeded",
        LlmError::ContentFiltered { .. } => "content_filter",
        LlmError::InvalidRequest { .. } => "upstream_invalid_request",
        LlmError::ThinkingBindingMismatch { .. } => "thinking_bound_to_a_different_conversation",
        LlmError::ContextOverflow { .. } => "context_length_exceeded",
        LlmError::UnsupportedCapability { .. } => "unsupported_capability",
        LlmError::LocalResourceExhausted { .. } => "local_resource_exhausted",
        LlmError::Transient { .. } => "upstream_unavailable",
        LlmError::Cancelled => "cancelled",
        _ => "upstream_error",
    }
}

impl IntoResponse for GatewayError {
    /// Renders the OpenAI error shape. The router re-renders it for Anthropic and Gemini routes.
    fn into_response(self) -> Response {
        self.into_dialect_response(ErrorDialect::OpenAi)
    }
}

/// The API whose error shape a response body uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorDialect {
    /// `{"error": {"message", "type", "param", "code"}}`, for every OpenAI-style route.
    OpenAi,
    /// `{"type": "error", "error": {"type", "message"}}`.
    Anthropic,
    /// `{"error": {"code", "message", "status"}}` with `google.rpc.Code` status names.
    Gemini,
}

impl ErrorDialect {
    /// The dialect of the route serving `path`.
    pub(crate) fn for_path(path: &str) -> Self {
        if path.starts_with("/v1/messages") {
            Self::Anthropic
        } else if path.starts_with("/v1beta/") {
            Self::Gemini
        } else {
            Self::OpenAi
        }
    }
}

impl From<IngressDialect> for ErrorDialect {
    fn from(dialect: IngressDialect) -> Self {
        match dialect {
            IngressDialect::AnthropicMessages => Self::Anthropic,
            IngressDialect::GeminiGenerate => Self::Gemini,
            IngressDialect::OpenResponses | IngressDialect::OpenAiChat => Self::OpenAi,
        }
    }
}

/// A rendered gateway error, kept on the response so the router can reshape it per dialect.
#[derive(Debug, Clone)]
pub(crate) struct ErrorShape {
    pub status: StatusCode,
    pub message: String,
    pub code: &'static str,
    openai_type: &'static str,
    retry_after_secs: Option<u64>,
}

impl ErrorShape {
    /// The error body in `dialect`'s shape.
    pub(crate) fn body(&self, dialect: ErrorDialect) -> Value {
        match dialect {
            ErrorDialect::OpenAi => json!({
                "error": {
                    "message": self.message,
                    "type": self.openai_type,
                    "param": null,
                    "code": self.code,
                }
            }),
            ErrorDialect::Anthropic => json!({
                "type": "error",
                "error": { "type": anthropic_error_type(self.status), "message": self.message },
            }),
            ErrorDialect::Gemini => {
                let mut error = json!({
                    "code": self.status.as_u16(),
                    "message": self.message,
                    "status": google_rpc_status(self.status),
                });
                if let Some(secs) = self.retry_after_secs {
                    error["details"] = json!([{
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": format!("{secs}s"),
                    }]);
                }
                json!({ "error": error })
            }
        }
    }
}

/// Anthropic's error `type` for an HTTP status, per its API error reference.
fn anthropic_error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        401 => "authentication_error",
        402 => "billing_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        504 => "timeout_error",
        500..=599 => "api_error",
        _ => "invalid_request_error",
    }
}

/// The `google.rpc.Code` name Google APIs pair with an HTTP status.
fn google_rpc_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 411 | 413 | 415 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        408 | 504 => "DEADLINE_EXCEEDED",
        409 => "ABORTED",
        429 => "RESOURCE_EXHAUSTED",
        499 => "CANCELLED",
        500 => "INTERNAL",
        501 => "UNIMPLEMENTED",
        502 | 503 => "UNAVAILABLE",
        _ => "UNKNOWN",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_dialect_gets_its_sdk_error_shape() {
        let err = GatewayError::RateLimited {
            message: "slow down".into(),
            retry_after_secs: 7,
        };
        let shape = err.shape();
        assert_eq!(
            shape.body(ErrorDialect::OpenAi),
            json!({"error":{"message":"slow down","type":"rate_limit_error","param":null,"code":"rate_limit_exceeded"}})
        );
        assert_eq!(
            shape.body(ErrorDialect::Anthropic),
            json!({"type":"error","error":{"type":"rate_limit_error","message":"slow down"}})
        );
        assert_eq!(
            shape.body(ErrorDialect::Gemini),
            json!({"error":{"code":429,"message":"slow down","status":"RESOURCE_EXHAUSTED",
                "details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"7s"}]}})
        );
        let resp = err.into_dialect_response(ErrorDialect::Anthropic);
        assert_eq!(resp.headers()["retry-after"], "7");
    }

    #[test]
    fn upstream_credential_failures_are_bad_gateway_not_unauthorized() {
        let err = GatewayError::Upstream(LlmError::auth_expired("token expired"));
        assert_eq!(err.status(), StatusCode::BAD_GATEWAY);
        let shape = err.shape();
        assert_eq!(shape.code, "upstream_auth_failed");
        assert_eq!(
            shape.body(ErrorDialect::Anthropic)["error"]["type"],
            "api_error"
        );
        assert!(shape.message.contains("gateway key was accepted"));
        let resp = err.into_dialect_response(ErrorDialect::OpenAi);
        assert_eq!(resp.headers()["x-should-retry"], "false");
    }

    #[test]
    fn a_failed_prefix_check_is_a_400_that_keeps_the_providers_sentence() {
        let err = GatewayError::Upstream(LlmError::ThinkingBindingMismatch {
            message: "messages.1.content.0: Invalid `signature` in `thinking` block. \
                      The block is bound to a different conversation."
                .into(),
            path: Some("messages.1.content.0".into()),
            provenance: Default::default(),
        });
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
        let shape = err.shape();
        assert_eq!(shape.code, "thinking_bound_to_a_different_conversation");
        assert!(
            shape
                .message
                .contains("The block is bound to a different conversation")
        );
        assert_eq!(
            shape.body(ErrorDialect::Anthropic)["error"]["type"],
            "invalid_request_error"
        );
    }

    #[test]
    fn budget_exhaustion_is_not_retryable() {
        let resp = GatewayError::BudgetExceeded("spent".into()).into_response();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers()["x-should-retry"], "false");
        assert!(!resp.headers().contains_key("retry-after"));
        let shape = resp.extensions().get::<ErrorShape>().unwrap();
        assert_eq!(
            shape.body(ErrorDialect::OpenAi)["error"]["type"],
            "insufficient_quota"
        );
        assert_eq!(
            shape.body(ErrorDialect::Gemini)["error"]["status"],
            "RESOURCE_EXHAUSTED"
        );
    }

    #[test]
    fn routes_map_to_their_error_dialect() {
        assert_eq!(
            ErrorDialect::for_path("/v1/messages"),
            ErrorDialect::Anthropic
        );
        assert_eq!(
            ErrorDialect::for_path("/v1/messages/count_tokens"),
            ErrorDialect::Anthropic
        );
        assert_eq!(
            ErrorDialect::for_path("/v1beta/models/x:generateContent"),
            ErrorDialect::Gemini
        );
        assert_eq!(
            ErrorDialect::for_path("/v1/chat/completions"),
            ErrorDialect::OpenAi
        );
    }
}
