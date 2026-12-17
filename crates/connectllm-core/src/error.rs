use serde::{Deserialize, Serialize};
use std::time::Duration;
use thiserror::Error;

/// Where an [`LlmError`] came from, for logs and diagnostics.
///
/// Every field is optional because errors raised before a request is sent have no upstream
/// details. `None` fields are omitted from JSON.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ErrorProvenance {
    /// Id of the endpoint the call went to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Model the call asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Usage recovered from an upstream success with an unusable payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<crate::Usage>,
    /// HTTP status of the upstream response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    /// The provider's request id from its response headers, to quote in a support request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_request_id: Option<String>,
    /// The provider's own error code or type, such as `rate_limit_error` or
    /// `RESOURCE_EXHAUSTED`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_code: Option<String>,
    /// Truncated and secret-redacted upstream body snippet for diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redacted_body: Option<String>,
    /// How long the provider asked callers to wait before retrying, in milliseconds, from a
    /// `Retry-After` header on a server error (Anthropic 529 overloaded, a 503). It sets the
    /// delay in [`LlmError::disposition`] for [`LlmError::Transient`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// True when ConnectLLM itself refused the call before sending it, because a budget cap
    /// (per call, or the client's global one) would be exceeded. The provider never saw the
    /// call, so its account is not out of quota. See [`LlmError::is_budget_refusal`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub budget_refusal: bool,
}

impl ErrorProvenance {
    /// Provenance naming the endpoint the call went to.
    pub fn for_endpoint(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: Some(endpoint.into()),
            ..Self::default()
        }
    }

    /// Sets the model the call asked for.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the upstream HTTP status.
    pub fn with_http_status(mut self, status: u16) -> Self {
        self.http_status = Some(status);
        self
    }

    /// Sets the provider's request id, when the response carried one.
    pub fn with_provider_request_id(mut self, id: Option<String>) -> Self {
        self.provider_request_id = id;
        self
    }
}

/// Which local runtime resource ran out, in [`LlmError::LocalResourceExhausted`]. Serialized in
/// snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LocalResourceKind {
    /// The model or its context did not fit in GPU memory.
    VramOom,
    /// The runtime's request queue or slots are full.
    QueueFull,
    /// The model is not loaded and the runtime would not load it for this call.
    ModelNotLoaded,
}

/// How a scheduler or batch pipeline should treat a failed call.
///
/// Serialized as a JSON object tagged by `kind` in snake_case. `RetryAfter` adds `after_ms`,
/// the delay in whole milliseconds, when it has one:
///
/// ```json
/// {"kind": "retry_after", "after_ms": 1500}
/// {"kind": "retry_after"}
/// {"kind": "refresh_auth_and_retry"}
/// {"kind": "failover_allowed"}
/// {"kind": "dead_letter_row"}
/// {"kind": "halt_pipeline"}
/// {"kind": "cancelled"}
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "DispositionRepr", from = "DispositionRepr")]
#[non_exhaustive]
pub enum ErrorDisposition {
    /// A transient failure: retry after the given delay, or after the caller's own backoff
    /// when `None`.
    RetryAfter(Option<Duration>),
    /// Credentials were rejected: refresh them and retry once.
    RefreshAuthAndRetry,
    /// This endpoint cannot serve the call right now: try the next endpoint in the route.
    FailoverAllowed,
    /// This input will fail the same way every time: set the row aside and carry on with the
    /// rest.
    DeadLetterRow,
    /// Retrying anything will not help (bad request, exhausted quota, missing capability): stop.
    HaltPipeline,
    /// The caller cancelled the call: stop without reporting a failure.
    Cancelled,
}

/// The serialized form of [`ErrorDisposition`].
#[derive(Serialize, Deserialize)]
struct DispositionRepr {
    kind: DispositionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    after_ms: Option<u64>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DispositionKind {
    RetryAfter,
    RefreshAuthAndRetry,
    FailoverAllowed,
    DeadLetterRow,
    HaltPipeline,
    Cancelled,
}

impl From<ErrorDisposition> for DispositionRepr {
    fn from(disposition: ErrorDisposition) -> Self {
        let (kind, after_ms) = match disposition {
            ErrorDisposition::RetryAfter(after) => (
                DispositionKind::RetryAfter,
                after.map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            ),
            ErrorDisposition::RefreshAuthAndRetry => (DispositionKind::RefreshAuthAndRetry, None),
            ErrorDisposition::FailoverAllowed => (DispositionKind::FailoverAllowed, None),
            ErrorDisposition::DeadLetterRow => (DispositionKind::DeadLetterRow, None),
            ErrorDisposition::HaltPipeline => (DispositionKind::HaltPipeline, None),
            ErrorDisposition::Cancelled => (DispositionKind::Cancelled, None),
        };
        Self { kind, after_ms }
    }
}

impl From<DispositionRepr> for ErrorDisposition {
    fn from(repr: DispositionRepr) -> Self {
        match repr.kind {
            DispositionKind::RetryAfter => {
                Self::RetryAfter(repr.after_ms.map(Duration::from_millis))
            }
            DispositionKind::RefreshAuthAndRetry => Self::RefreshAuthAndRetry,
            DispositionKind::FailoverAllowed => Self::FailoverAllowed,
            DispositionKind::DeadLetterRow => Self::DeadLetterRow,
            DispositionKind::HaltPipeline => Self::HaltPipeline,
            DispositionKind::Cancelled => Self::Cancelled,
        }
    }
}

/// Every error a ConnectLLM call can return, classified by what the caller should do next.
///
/// Each variant maps to one [`ErrorDisposition`] through [`disposition`](Self::disposition),
/// which retry, failover and batch pipelines act on. Variants that come from an upstream
/// response carry an [`ErrorProvenance`]; `message` fields are human-readable and not meant to
/// be parsed.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LlmError {
    /// The provider throttled the call (HTTP 429 or its equivalent). Retry after `retry_after`.
    #[error("rate limited by {endpoint} (retry_after={retry_after:?}): {message}", endpoint = provenance.endpoint.as_deref().unwrap_or("unknown"))]
    RateLimited {
        /// What the provider said.
        message: String,
        /// The provider's requested wait (`Retry-After`, `retry-after-ms`, Gemini
        /// `RetryInfo`), if it sent one.
        retry_after: Option<Duration>,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// An account quota or a ConnectLLM budget cap would be exceeded. Halts the pipeline.
    #[error("quota or budget exceeded: {message}")]
    QuotaExceeded {
        /// What was exceeded.
        message: String,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// The input does not fit in the model's context window. Dead-letters the row.
    #[error("context window overflow ({requested:?} > {limit:?}): {message}")]
    ContextOverflow {
        /// What the provider said.
        message: String,
        /// The context window in tokens, when known.
        limit: Option<u64>,
        /// The tokens the request needed, when known.
        requested: Option<u64>,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// The provider's safety system refused the input or output. Dead-letters the row.
    #[error("content filtered by safety policy: {message}")]
    ContentFiltered {
        /// What the provider said.
        message: String,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// Credentials were rejected or have expired (HTTP 401, or a 403 that says the token
    /// expired). Refresh them and retry once.
    #[error("authentication expired or invalid: {message}")]
    AuthExpired {
        /// What went wrong.
        message: String,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// A failure that may pass on retry: a network error, timeout, provider 5xx, or a stream
    /// cut off before its end.
    #[error("transient upstream/transport failure: {message}")]
    Transient {
        /// What went wrong.
        message: String,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// The request is malformed or refused by policy, and retrying it unchanged will fail
    /// again. Also used for responses that cannot be parsed.
    #[error("invalid request: {message}")]
    InvalidRequest {
        /// What is wrong with the request.
        message: String,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// A thinking block in the request failed Anthropic's prefix check: something before it
    /// (the system prompt, the tools or an earlier message) changed after the model produced
    /// it, so the block is "bound to a different conversation". A 400 from the provider.
    ///
    /// Retrying the same request fails again. The conversation can carry on by sending the
    /// request with [`PrefixMismatchBehavior::DropBlock`](crate::PrefixMismatchBehavior), at
    /// the cost of the dropped reasoning; ConnectLLM does not do that by itself. The durable
    /// fix is a conversation that only grows. Halts the pipeline, like
    /// [`InvalidRequest`](Self::InvalidRequest).
    #[error("thinking block bound to a different conversation: {message}")]
    ThinkingBindingMismatch {
        /// What the provider said.
        message: String,
        /// Where the first invalid block is, as the provider counted it (for example
        /// `messages.1.content.0`), when its message names one. Its numbering can be lower than
        /// your array's when the history holds system messages or consecutive turns of one
        /// role.
        path: Option<String>,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
    /// The call's [`CancellationToken`](crate::CancellationToken) fired.
    #[error("request cancelled")]
    Cancelled,
    /// The target cannot do what the request asks, and the
    /// [`DegradationPolicy`](crate::DegradationPolicy) does not allow emulating or dropping it.
    #[error("unsupported capability `{capability}` on {endpoint}/{model}")]
    UnsupportedCapability {
        /// The missing feature, for example `json_schema` or `logprobs`.
        capability: String,
        /// Id of the endpoint that lacks it.
        endpoint: String,
        /// The model that lacks it.
        model: String,
    },
    /// A local runtime ran out of memory, queue space or loaded models. Fail over to another
    /// endpoint.
    #[error("local compute resource exhausted ({kind:?}): {message}")]
    LocalResourceExhausted {
        /// Which resource ran out.
        kind: LocalResourceKind,
        /// What the runtime said.
        message: String,
        /// Where the error came from.
        provenance: Box<ErrorProvenance>,
    },
}

impl LlmError {
    /// An [`LlmError::InvalidRequest`] with no provenance.
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::InvalidRequest {
            message: message.into(),
            provenance: Box::default(),
        }
    }

    /// An [`LlmError::Transient`] with no provenance.
    pub fn transient(message: impl Into<String>) -> Self {
        Self::Transient {
            message: message.into(),
            provenance: Box::default(),
        }
    }

    /// An [`LlmError::AuthExpired`] with no provenance.
    pub fn auth_expired(message: impl Into<String>) -> Self {
        Self::AuthExpired {
            message: message.into(),
            provenance: Box::default(),
        }
    }

    /// An [`LlmError::UnsupportedCapability`].
    pub fn unsupported(
        capability: impl Into<String>,
        endpoint: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self::UnsupportedCapability {
            capability: capability.into(),
            endpoint: endpoint.into(),
            model: model.into(),
        }
    }

    /// How a caller should react to this error: retry, fail over, dead-letter or halt.
    pub fn disposition(&self) -> ErrorDisposition {
        match self {
            Self::RateLimited { retry_after, .. } => ErrorDisposition::RetryAfter(*retry_after),
            Self::Transient { provenance, .. } => {
                ErrorDisposition::RetryAfter(provenance.retry_after_ms.map(Duration::from_millis))
            }
            Self::AuthExpired { .. } => ErrorDisposition::RefreshAuthAndRetry,
            Self::LocalResourceExhausted { .. } => ErrorDisposition::FailoverAllowed,
            Self::ContextOverflow { .. } | Self::ContentFiltered { .. } => {
                ErrorDisposition::DeadLetterRow
            }
            Self::QuotaExceeded { .. }
            | Self::InvalidRequest { .. }
            | Self::ThinkingBindingMismatch { .. }
            | Self::UnsupportedCapability { .. } => ErrorDisposition::HaltPipeline,
            Self::Cancelled => ErrorDisposition::Cancelled,
        }
    }

    /// A [`QuotaExceeded`](Self::QuotaExceeded) error for a call that a ConnectLLM budget cap
    /// refused before it was sent. [`is_budget_refusal`](Self::is_budget_refusal) is true for
    /// it.
    pub fn budget_exceeded(message: impl Into<String>) -> Self {
        Self::QuotaExceeded {
            message: message.into(),
            provenance: Box::new(ErrorProvenance {
                budget_refusal: true,
                ..ErrorProvenance::default()
            }),
        }
    }

    /// True when ConnectLLM refused the call locally because a budget cap would be exceeded
    /// (a per-call cap, the client's global cap, or an accounting sink that rejected the
    /// attempt). False for a provider's own quota or billing error, which is a
    /// [`QuotaExceeded`](Self::QuotaExceeded) too: tell the two apart before telling someone
    /// to check their provider account.
    pub fn is_budget_refusal(&self) -> bool {
        matches!(self, Self::QuotaExceeded { provenance, .. } if provenance.budget_refusal)
    }

    /// Where the error came from, for variants that carry an [`ErrorProvenance`].
    pub fn provenance(&self) -> Option<&ErrorProvenance> {
        match self {
            Self::RateLimited { provenance, .. }
            | Self::QuotaExceeded { provenance, .. }
            | Self::ContextOverflow { provenance, .. }
            | Self::ContentFiltered { provenance, .. }
            | Self::AuthExpired { provenance, .. }
            | Self::Transient { provenance, .. }
            | Self::InvalidRequest { provenance, .. }
            | Self::ThinkingBindingMismatch { provenance, .. }
            | Self::LocalResourceExhausted { provenance, .. } => Some(provenance),
            Self::Cancelled | Self::UnsupportedCapability { .. } => None,
        }
    }

    /// Mutable access to the [`ErrorProvenance`], for variants that carry one.
    pub fn provenance_mut(&mut self) -> Option<&mut ErrorProvenance> {
        match self {
            Self::RateLimited { provenance, .. }
            | Self::QuotaExceeded { provenance, .. }
            | Self::ContextOverflow { provenance, .. }
            | Self::ContentFiltered { provenance, .. }
            | Self::AuthExpired { provenance, .. }
            | Self::Transient { provenance, .. }
            | Self::InvalidRequest { provenance, .. }
            | Self::ThinkingBindingMismatch { provenance, .. }
            | Self::LocalResourceExhausted { provenance, .. } => Some(provenance),
            Self::Cancelled | Self::UnsupportedCapability { .. } => None,
        }
    }
}
