use serde::{Deserialize, Serialize};

/// One rate-limit bucket as the provider reported it on a response: how many of a resource a
/// key may use per window, how many are left now, and when the bucket refills.
///
/// Every field is optional because providers report different parts. Counts are in the
/// bucket's own unit (requests or tokens; see [`RateLimits`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RateLimitWindow {
    /// The most the key may use in a window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
    /// What is left of the limit now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<u64>,
    /// Milliseconds from the moment the response arrived until the bucket is full again.
    /// Providers send an absolute time (Anthropic) or a duration (OpenAI); both are converted
    /// to a wait, so the value is only as fresh as the response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_in_ms: Option<u64>,
}

impl RateLimitWindow {
    /// True when the provider reported none of the fields.
    pub fn is_empty(&self) -> bool {
        self.limit.is_none() && self.remaining.is_none() && self.resets_in_ms.is_none()
    }

    /// The share of the limit already used, `0.0` to `1.0`, when both the limit and the
    /// remaining count are known and the limit is not zero.
    pub fn used_fraction(&self) -> Option<f64> {
        let (limit, remaining) = (self.limit?, self.remaining?);
        if limit == 0 {
            return None;
        }
        Some(1.0 - (remaining.min(limit) as f64 / limit as f64))
    }
}

/// The rate-limit state a provider reported on a response, read from its headers (Anthropic
/// `anthropic-ratelimit-*`, OpenAI and compatible `x-ratelimit-*`). Set on
/// [`ResponseMeta::rate_limits`](crate::ResponseMeta::rate_limits) when the response carried
/// any; use it to slow down before the provider answers `429`.
///
/// Anthropic reports `tokens` as the most restrictive of the key's token limits and the
/// input and output limits separately; OpenAI reports requests and tokens only.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RateLimits {
    /// Requests per window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests: Option<RateLimitWindow>,
    /// Input plus output tokens per window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<RateLimitWindow>,
    /// Input tokens per window (Anthropic).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<RateLimitWindow>,
    /// Output tokens per window (Anthropic).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<RateLimitWindow>,
}

impl RateLimits {
    /// True when the provider reported no bucket.
    pub fn is_empty(&self) -> bool {
        self.requests.is_none()
            && self.tokens.is_none()
            && self.input_tokens.is_none()
            && self.output_tokens.is_none()
    }

    /// The bucket closest to its limit, as `(name, window)`, by [`RateLimitWindow::used_fraction`].
    /// Names are `requests`, `tokens`, `input_tokens` and `output_tokens`.
    pub fn tightest(&self) -> Option<(&'static str, RateLimitWindow)> {
        [
            ("requests", self.requests),
            ("tokens", self.tokens),
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
        ]
        .into_iter()
        .filter_map(|(name, window)| Some((name, window?, window?.used_fraction()?)))
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(name, window, _)| (name, window))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tightest_bucket_is_the_one_closest_to_its_limit() {
        let limits = RateLimits {
            requests: Some(RateLimitWindow {
                limit: Some(100),
                remaining: Some(90),
                resets_in_ms: None,
            }),
            output_tokens: Some(RateLimitWindow {
                limit: Some(1_000),
                remaining: Some(50),
                resets_in_ms: Some(2_000),
            }),
            ..RateLimits::default()
        };
        let (name, window) = limits.tightest().expect("a bucket");
        assert_eq!(name, "output_tokens");
        assert_eq!(window.resets_in_ms, Some(2_000));
        assert!(RateLimits::default().tightest().is_none());
        assert!(RateLimits::default().is_empty());
    }

    #[test]
    fn a_window_without_a_limit_has_no_used_fraction() {
        assert_eq!(RateLimitWindow::default().used_fraction(), None);
        let spent = RateLimitWindow {
            limit: Some(10),
            remaining: Some(0),
            resets_in_ms: None,
        };
        assert_eq!(spent.used_fraction(), Some(1.0));
        let over = RateLimitWindow {
            limit: Some(10),
            remaining: Some(99),
            resets_in_ms: None,
        };
        assert_eq!(over.used_fraction(), Some(0.0));
    }
}
