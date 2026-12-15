use crate::{ModelPricing, Usage};
use serde::{Deserialize, Serialize};

/// Admission data for one routed chat invocation. All amounts are integer microdollars.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptQuote {
    pub request_id: String,
    pub attempt_id: String,
    pub endpoint: String,
    pub model: String,
    pub price_source: PriceSource,
    pub pricing: Option<ModelPricing>,
    /// Conservative token estimate, not a guarantee of final cost. None means unpriced.
    pub upper_microdollars: Option<u64>,
    /// Logical call cap before this attempt, excluding earlier holds and charges.
    pub remaining_microdollars: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PriceSource {
    Free,
    Catalog,
    Fallback,
    Unknown,
    Replay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttemptOutcome {
    Success,
    Rejected,
    Cancelled,
    Deadline,
    Dropped,
    Failed,
    Replay,
}

/// Confidence in the charge, independent of the reason the attempt ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Measurement {
    NeverDispatched,
    /// The provider answered with an HTTP status it does not bill (a 4xx other than 408 or
    /// 499, or 503 or 529) and reported no usage. Nothing is retained.
    NotBilled,
    Unknown,
    Partial,
    Estimated,
    Confirmed,
}

/// Replace the previous row for this attempt only when the revision increases.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptReceipt {
    pub quote: AttemptQuote,
    pub revision: u64,
    pub outcome: AttemptOutcome,
    pub measurement: Measurement,
    pub provider_request_id: Option<String>,
    /// Counts before SDK estimation. The provider price lives in provider_microdollars.
    pub usage: Usage,
    pub provider_microdollars: Option<u64>,
    pub estimated_microdollars: Option<u64>,
    /// Amount retained by the in-process guard, including conservative unresolved holds.
    pub retained_microdollars: Option<u64>,
}

impl AttemptReceipt {
    /// Create a replacement snapshot after external verification of the final charge.
    pub fn confirmed(&self, cost: u64) -> Option<Self> {
        if self.measurement == Measurement::NeverDispatched {
            return None;
        }
        let mut next = self.clone();
        next.revision = self.revision.checked_add(1)?;
        next.measurement = Measurement::Confirmed;
        next.provider_microdollars = Some(cost);
        next.retained_microdollars = Some(cost);
        Some(next)
    }
}
