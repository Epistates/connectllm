use crate::DegradationPolicy;
use serde::{Deserialize, Serialize};
pub use tokio_util::sync::CancellationToken;

/// How smart routing ranks the endpoints that can serve a call. Serialized in snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SmartStrategy {
    /// Lowest measured latency first. Routes never measured rank last.
    Fastest,
    /// Minimize measured first-token latency and the route error penalty.
    FirstToken,
    /// Predict completion using effective throughput and the output allowance
    /// (512 when unspecified), floored at first-token latency, plus error penalty.
    Completion,
    /// Lowest blended token price first, with local endpoints counted as free. Ties go to the
    /// faster route.
    Cheapest,
    /// Forecast request cost using input size, mode, geography, observed cache fraction
    /// for affinity calls and the requested output allowance (512 when unspecified).
    /// Budget admission remains conservative and separate.
    EstimatedCost,
    /// Local endpoints that have the model ready first, then cloud endpoints, then local
    /// endpoints that would have to load it.
    LocalFirst,
    /// The same [`ChatRequest::cache_affinity_key`](crate::ChatRequest::cache_affinity_key)
    /// always starts at the same endpoint, so its provider-side prompt cache stays warm.
    CacheSticky,
}

/// Where a call may go.
///
/// Serialized as an object tagged by `mode`: `{"mode": "pinned", "endpoint": …, "model": …}`
/// or `{"mode": "smart", "strategy": …, …}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RoutingPolicy {
    /// Exactly one endpoint and model, with no fallback. Use it for deterministic workloads
    /// that must never drift to another model.
    Pinned {
        /// Id of the endpoint to call.
        endpoint: String,
        /// Model id to send to that endpoint.
        model: String,
    },
    /// Dynamic routing across endpoints, chosen explicitly.
    Smart {
        /// How candidates are ranked.
        strategy: SmartStrategy,
        /// Consider only zero-data-retention endpoints. Defaults to `false`.
        #[serde(default)]
        require_zdr: bool,
        /// Consider only local endpoints. Defaults to `false`.
        #[serde(default)]
        require_local: bool,
        /// Candidate `(endpoint id, model id)` pairs. When empty, every endpoint that serves
        /// the request's model is a candidate. Either way `strategy` ranks them. Omitted from
        /// JSON when empty.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        fallback_chain: Vec<(String, String)>,
    },
}

impl RoutingPolicy {
    /// A pinned policy as a smart policy whose only candidate is the pinned target, so that
    /// ZDR or local requirements can be enforced on it. Smart policies are returned unchanged.
    fn into_constrained_pin(self) -> Self {
        match self {
            RoutingPolicy::Pinned { endpoint, model } => RoutingPolicy::Smart {
                strategy: SmartStrategy::LocalFirst,
                require_zdr: false,
                require_local: false,
                fallback_chain: vec![(endpoint, model)],
            },
            smart => smart,
        }
    }
}

/// Per-call settings that travel beside the request: cancellation, routing, degradation,
/// budget and tracing.
///
/// Build one with [`pinned`](Self::pinned) or [`smart`](Self::smart) and the `with_*`
/// methods. Every model trait method takes one.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CallContext {
    /// Cancels the call when triggered. The engine checks it before dispatch and between
    /// stream items, and ends the call with [`LlmError::Cancelled`](crate::LlmError::Cancelled).
    pub cancel: CancellationToken,
    /// Absolute monotonic deadline across queueing, retries and stream consumption.
    pub deadline: Option<std::time::Instant>,
    /// Allow automatic chat retry and failover. Disable for non-repeatable calls.
    pub allow_retries: bool,
    /// Where the call may go.
    pub routing: RoutingPolicy,
    /// What to do when the target lacks a requested capability. Defaults to
    /// [`DegradationPolicy::Strict`].
    pub degradation: DegradationPolicy,
    /// Admission limit in microdollars. The actual cost may exceed the estimate.
    pub budget_cap_microdollars: Option<u64>,
    /// Caller's id for this call, sent upstream as `x-client-request-id` and recorded in logs.
    /// Empty (the default) means none.
    pub request_id: String,
    /// W3C `traceparent` sent on every upstream request of this call, so provider-side spans
    /// join the caller's trace. Set it with [`with_traceparent`](Self::with_traceparent).
    pub traceparent: Option<String>,
}

impl CallContext {
    /// Limit this call, including queueing and stream consumption.
    pub fn with_deadline(mut self, deadline: std::time::Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }
    /// Controls automated chat retries and fallback attempts for this call.
    pub fn with_retries(mut self, enabled: bool) -> Self {
        self.allow_retries = enabled;
        self
    }

    /// A context pinned to `model` on `endpoint`, with a fresh cancellation token, `Strict`
    /// degradation, no budget cap and no request id.
    pub fn pinned(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            cancel: CancellationToken::new(),
            deadline: None,
            allow_retries: true,
            routing: RoutingPolicy::Pinned {
                endpoint: endpoint.into(),
                model: model.into(),
            },
            degradation: DegradationPolicy::Strict,
            budget_cap_microdollars: None,
            request_id: String::new(),
            traceparent: None,
        }
    }

    /// A smart-routing context using `strategy` across every endpoint that serves the model,
    /// with no ZDR or local requirement and otherwise the same defaults as
    /// [`pinned`](Self::pinned).
    pub fn smart(strategy: SmartStrategy) -> Self {
        Self {
            cancel: CancellationToken::new(),
            deadline: None,
            allow_retries: true,
            routing: RoutingPolicy::Smart {
                strategy,
                require_zdr: false,
                require_local: false,
                fallback_chain: Vec::new(),
            },
            degradation: DegradationPolicy::Strict,
            budget_cap_microdollars: None,
            request_id: String::new(),
            traceparent: None,
        }
    }

    /// Uses `cancel` as the call's cancellation token, for example a child of a token that
    /// cancels a whole job.
    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.cancel = cancel;
        self
    }

    /// Sets the [`DegradationPolicy`].
    pub fn with_degradation(mut self, degradation: DegradationPolicy) -> Self {
        self.degradation = degradation;
        self
    }

    /// Caps this call's cost at `cap` microdollars (1e-6 USD).
    pub fn with_budget_cap_microdollars(mut self, cap: u64) -> Self {
        self.budget_cap_microdollars = Some(cap);
        self
    }

    /// Sets the caller's request id (see [`request_id`](Self::request_id)).
    pub fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = request_id.into();
        self
    }

    /// Propagates a W3C trace context to upstream requests. A value that isn't a valid
    /// version-00 `traceparent` (`00-<32 hex>-<16 hex>-<2 hex>`, ids not all zero) is ignored,
    /// so a malformed header from a client never reaches a provider.
    pub fn with_traceparent(mut self, traceparent: impl Into<String>) -> Self {
        let value = traceparent.into();
        self.traceparent = is_valid_traceparent(&value).then_some(value);
        self
    }

    /// Requires a zero-data-retention endpoint. On a pinned context with `true`,
    /// the context becomes a smart context whose only candidate is the pinned endpoint and
    /// model, so the requirement is enforced (the call fails if the pinned endpoint does not
    /// meet it) without ever routing anywhere else.
    pub fn with_require_zdr(mut self, require_zdr_flag: bool) -> Self {
        if require_zdr_flag {
            self.routing = self.routing.into_constrained_pin();
        }
        if let RoutingPolicy::Smart { require_zdr, .. } = &mut self.routing {
            *require_zdr = require_zdr_flag;
        }
        self
    }

    /// Requires a local endpoint. On a pinned context with `true`, behaves like
    /// [`with_require_zdr`](Self::with_require_zdr): the pinned target stays the only
    /// candidate and the call fails if it is not local.
    pub fn with_require_local(mut self, require_local_flag: bool) -> Self {
        if require_local_flag {
            self.routing = self.routing.into_constrained_pin();
        }
        if let RoutingPolicy::Smart { require_local, .. } = &mut self.routing {
            *require_local = require_local_flag;
        }
        self
    }

    /// Sets the smart-routing candidates as `(endpoint id, model id)` pairs; the strategy
    /// still ranks them. Has no effect on a pinned context: pinning is the promise never to
    /// send the call anywhere else.
    pub fn with_fallback_chain(mut self, chain: Vec<(String, String)>) -> Self {
        if let RoutingPolicy::Smart { fallback_chain, .. } = &mut self.routing {
            *fallback_chain = chain;
        }
        self
    }
}

fn is_valid_traceparent(value: &str) -> bool {
    let parts: Vec<&str> = value.split('-').collect();
    let hex_of = |part: &str, len: usize| {
        part.len() == len
            && part
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    matches!(parts.as_slice(), [version, trace_id, parent_id, flags]
        if *version == "00"
            && hex_of(trace_id, 32)
            && hex_of(parent_id, 16)
            && hex_of(flags, 2)
            && trace_id.bytes().any(|b| b != b'0')
            && parent_id.bytes().any(|b| b != b'0'))
}

#[cfg(test)]
mod tests {
    use super::CallContext;

    #[test]
    fn traceparent_is_kept_only_when_valid() {
        let valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let ctx = CallContext::pinned("ep", "m").with_traceparent(valid);
        assert_eq!(ctx.traceparent.as_deref(), Some(valid));

        for bad in [
            "",
            "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\nx: y",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
        ] {
            let ctx = CallContext::pinned("ep", "m").with_traceparent(bad);
            assert_eq!(ctx.traceparent, None, "{bad:?}");
        }
    }
}
