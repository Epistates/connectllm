use crate::{ChatRequest, ContentBlock, LlmError, Message, ReasoningBlock};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::collections::BTreeMap;

/// Fixed-point list prices for one model, per 1,000,000 tokens in microdollars
/// ($1.00 = 1_000_000 microdollars).
///
/// [`Usage::estimate_cost_microdollars`] prices a call in four steps:
///
/// 0. **Date.** If a [`scheduled`](Self::scheduled) price change has taken effect by the time
///    of the call, the latest such change's pricing is used in place of this one for the steps
///    below.
/// 1. **Tier.** If the call's total input tokens exceed
///    [`long_context`](Self::long_context)'s threshold, every token in the call is priced at
///    that tier's rates (OpenAI's over-272K tier, Gemini's prompt-length tiers, Claude Haiku
///    5.5's over-100K tier). Tiers nest: a tier may carry its own higher `long_context`.
/// 2. **Multipliers.** The token cost is multiplied by every entry of
///    [`multipliers_permille`](Self::multipliers_permille) that matches how the call ran, as
///    reported in [`Usage::speed`], [`Usage::service_tier`], [`Usage::inference_geo`] and
///    [`Usage::completion_window`], and by the [`time_windows`](Self::time_windows) multiplier
///    for the hour of the call.
/// 3. **Tool fees.** Each billable server-side tool call in [`Usage::server_tool_calls`] adds
///    its [`tool_call_micros`](Self::tool_call_micros) fee. Multipliers do not apply to fees.
///
/// Only the base pricing's multipliers and tool fees are used; a tier contributes token rates.
/// Absent cache rates fall back as documented on each field, ending at the input rate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelPricing {
    /// Uncached input tokens.
    pub input_micros_per_1m: u64,
    /// Output tokens, reasoning included.
    pub output_micros_per_1m: u64,
    /// Input tokens read from the prompt cache. Falls back to the input rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_micros_per_1m: Option<u64>,
    /// Cache writes with a 5-minute TTL (Anthropic's default), and writes whose TTL the provider
    /// did not report. Falls back to the 30-minute rate, then the input rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_5m_micros_per_1m: Option<u64>,
    /// Cache writes with a 1-hour TTL. Falls back to the 5-minute rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h_micros_per_1m: Option<u64>,
    /// Cache writes with a 30-minute TTL (OpenAI GPT-5.6 and later). Falls back to the
    /// 5-minute rate, then the input rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_30m_micros_per_1m: Option<u64>,
    /// Cache writes with a 12-hour TTL (OpenAI GPT-5.6 and later). Falls back to the
    /// 30-minute rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_12h_micros_per_1m: Option<u64>,
    /// Rates for calls whose total input tokens exceed a threshold. The whole call, not just
    /// the tokens past the threshold, is priced at the tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context: Option<Box<LongContextPricing>>,
    /// Multipliers on the token cost in parts per thousand (`2000` doubles it, `500` halves
    /// it), keyed `<dimension>:<value>` in lowercase:
    ///
    /// - `speed:<v>` matches [`Usage::speed`], for example `speed:fast` (Anthropic fast mode);
    /// - `tier:<v>` matches [`Usage::service_tier`], for example `tier:flex` or
    ///   `tier:priority`;
    /// - `geo:<v>` matches [`Usage::inference_geo`], for example `geo:us`;
    /// - `window:<v>` matches [`Usage::completion_window`], for example `window:8h` (an OpenAI
    ///   background response's discounted completion window).
    ///
    /// Values are compared ignoring ASCII case. Matching multipliers compose by
    /// multiplication; a dimension with no matching key, or that the usage leaves unset,
    /// counts as 1000 (no change).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub multipliers_permille: BTreeMap<String, u32>,
    /// Fee per billable server-side tool call in microdollars, keyed by the tool names used in
    /// [`Usage::server_tool_calls`] (`web_search`, `web_fetch`, `code_execution`,
    /// `file_search`, ...). Anthropic web search at $10 per 1,000 searches is `10_000`. A tool
    /// with no entry is not charged.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tool_call_micros: BTreeMap<String, u64>,
    /// Multipliers for calls made during set hours of the week (UTC), such as an off-peak
    /// discount. When several windows cover the time of a call, the highest multiplier
    /// applies; it composes with the [`multipliers_permille`](Self::multipliers_permille) by
    /// multiplication.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub time_windows: Vec<TimeWindow>,
    /// Price changes announced for a later date. From each change's
    /// [`effective_from`](ScheduledPricing::effective_from) on, calls are priced at its
    /// [`pricing`](ScheduledPricing::pricing), which replaces these rates, tiers, multipliers,
    /// time windows and tool fees in full; when several have taken effect, the latest wins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scheduled: Vec<ScheduledPricing>,
}

/// A multiplier for calls made during set hours of set days of the week, in UTC. See
/// [`ModelPricing::time_windows`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TimeWindow {
    /// The days it covers, numbered as in ISO 8601: 1 is Monday and 7 is Sunday.
    pub weekdays: Vec<u8>,
    /// The first hour it covers, 0 to 23 (UTC).
    pub from_hour: u8,
    /// The hour it ends, exclusive, 1 to 24 (UTC).
    pub to_hour: u8,
    /// The multiplier in parts per thousand (`500` halves the token cost).
    pub permille: u32,
}

impl TimeWindow {
    /// A window covering `from_hour` up to `to_hour` (UTC) on `weekdays` (1 is Monday, 7 is
    /// Sunday).
    pub fn new(weekdays: impl Into<Vec<u8>>, from_hour: u8, to_hour: u8, permille: u32) -> Self {
        Self {
            weekdays: weekdays.into(),
            from_hour,
            to_hour,
            permille,
        }
    }

    /// Whether the window covers the instant `unix_secs` (seconds since the Unix epoch).
    pub fn covers(&self, unix_secs: u64) -> bool {
        let days = unix_secs / 86_400;
        // 1970-01-01 was a Thursday (ISO day 4).
        let weekday = ((days + 3) % 7) as u8 + 1;
        let hour = ((unix_secs % 86_400) / 3_600) as u8;
        self.weekdays.contains(&weekday) && self.from_hour <= hour && hour < self.to_hour
    }
}

/// A price change announced for a later date. See [`ModelPricing::scheduled`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScheduledPricing {
    /// When the change takes effect, in seconds since the Unix epoch. Serialized as an
    /// RFC 3339 UTC time (`2027-01-01T00:00:00Z`); a bare date (`2027-01-01`, midnight UTC) is
    /// also read.
    #[serde(with = "utc_seconds")]
    pub effective_from: u64,
    /// The complete pricing from then on. Its own `scheduled` changes are ignored.
    pub pricing: ModelPricing,
}

impl ScheduledPricing {
    /// A change to `pricing` at `effective_from` (seconds since the Unix epoch).
    pub fn new(effective_from: u64, pricing: ModelPricing) -> Self {
        Self {
            effective_from,
            pricing,
        }
    }

    /// Reads `YYYY-MM-DDTHH:MM:SSZ` or `YYYY-MM-DD` (midnight) as seconds since the Unix
    /// epoch, UTC, for years 1970 to 9999. Returns `None` for anything else.
    pub fn parse_utc(text: &str) -> Option<u64> {
        utc_seconds::parse(text)
    }
}

/// RFC 3339 UTC times as seconds since the Unix epoch, without a date-time dependency.
mod utc_seconds {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    fn days_in_month(year: u64, month: u64) -> u64 {
        match month {
            2 if year.is_multiple_of(4)
                && (!year.is_multiple_of(100) || year.is_multiple_of(400)) =>
            {
                29
            }
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        }
    }

    /// Days from 1970-01-01 to the civil date, for years from 1970 (Howard Hinnant's
    /// `days_from_civil`).
    fn days_from_civil(year: u64, month: u64, day: u64) -> u64 {
        let y = if month <= 2 { year - 1 } else { year };
        let (era, yoe) = (y / 400, y % 400);
        let doy = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    fn civil_from_days(days: u64) -> (u64, u64, u64) {
        let z = days + 719_468;
        let (era, doe) = (z / 146_097, z % 146_097);
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + u64::from(month <= 2);
        (year, month, day)
    }

    pub(super) fn parse(text: &str) -> Option<u64> {
        let number = |s: &str| -> Option<u64> {
            (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse().ok())
                .flatten()
        };
        let (date, time) = match text.split_once('T') {
            Some((date, time)) => (date, Some(time.strip_suffix('Z')?)),
            None => (text, None),
        };
        let (year, rest) = date.split_once('-')?;
        let (month, day) = rest.split_once('-')?;
        if (year.len(), month.len(), day.len()) != (4, 2, 2) {
            return None;
        }
        let (year, month, day) = (number(year)?, number(month)?, number(day)?);
        if year < 1970 || !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month)
        {
            return None;
        }
        let secs = match time {
            None => 0,
            Some(time) => {
                let mut parts = time.split(':');
                let mut field = |max: u64| {
                    parts
                        .next()
                        .filter(|p| p.len() == 2)
                        .and_then(number)
                        .filter(|&n| n <= max)
                };
                let (h, m, s) = (field(23)?, field(59)?, field(59)?);
                if parts.next().is_some() {
                    return None;
                }
                h * 3_600 + m * 60 + s
            }
        };
        Some(days_from_civil(year, month, day) * 86_400 + secs)
    }

    pub(super) fn format(secs: u64) -> String {
        let (year, month, day) = civil_from_days(secs / 86_400);
        let rem = secs % 86_400;
        format!(
            "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
            rem / 3_600,
            rem % 3_600 / 60,
            rem % 60
        )
    }

    pub(super) fn serialize<S: Serializer>(secs: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format(*secs))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        let text = String::deserialize(deserializer)?;
        parse(&text).ok_or_else(|| {
            D::Error::custom(format!(
                "`{text}` is not a UTC time like 2027-01-01T00:00:00Z or a date like 2027-01-01"
            ))
        })
    }
}

/// Seconds since the Unix epoch now, or 0 if the clock is before it.
fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A long-context price tier: the rates for a call whose total input tokens exceed
/// `threshold_input_tokens`. See [`ModelPricing::long_context`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LongContextPricing {
    /// The tier applies when a call's total input tokens (Total Input Semantics) are greater
    /// than this; a call of exactly this many input tokens is priced at the base rates.
    pub threshold_input_tokens: u64,
    /// The tier's token rates. Its multipliers and tool fees are ignored in favour of the base
    /// pricing's.
    pub pricing: ModelPricing,
}

impl LongContextPricing {
    /// A tier priced at `pricing` for calls with more than `threshold_input_tokens` input
    /// tokens.
    pub fn new(threshold_input_tokens: u64, pricing: ModelPricing) -> Self {
        Self {
            threshold_input_tokens,
            pricing,
        }
    }
}

/// How a call ran, or asks to run, for selecting
/// [`ModelPricing::multipliers_permille`]. Each field selects the `speed:`, `tier:`, `geo:` or
/// `window:` multiplier of the same value; `None` selects none.
///
/// Build one from a call's [`Usage`] (what the provider reported) or from a [`ChatRequest`]
/// (what it asked for) with `From`. A request's completion window is left out, so a hold for
/// a background response stays at the undiscounted price until its usage is known.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BillingMode<'a> {
    /// The speed mode, such as `fast`.
    pub speed: Option<&'a str>,
    /// The service tier, such as `flex`, `priority` or `standard`.
    pub service_tier: Option<&'a str>,
    /// The inference geography, such as `us`.
    pub inference_geo: Option<&'a str>,
    /// The completion window of a background response, such as `2h` or `8h`.
    pub completion_window: Option<&'a str>,
}

impl<'a> From<&'a Usage> for BillingMode<'a> {
    fn from(usage: &'a Usage) -> Self {
        Self {
            speed: usage.speed.as_deref(),
            service_tier: usage.service_tier.as_deref(),
            inference_geo: usage.inference_geo.as_deref(),
            completion_window: usage.completion_window.as_deref(),
        }
    }
}

impl<'a> From<&'a ChatRequest> for BillingMode<'a> {
    fn from(request: &'a ChatRequest) -> Self {
        Self {
            speed: request.speed.as_deref(),
            service_tier: request.service_tier.as_deref(),
            inference_geo: request.inference_geo.as_deref(),
            completion_window: None,
        }
    }
}

impl ModelPricing {
    /// How much a quote's input-token estimate is scaled before it is compared with a
    /// long-context threshold in [`upper_bound`](Self::upper_bound). Estimates of 4 bytes per
    /// token undercount code, JSON and non-Latin text by up to about 2x, so a call estimated
    /// at more than half the threshold could still cross it.
    pub const ESTIMATE_HEADROOM: u64 = 2;

    /// Pricing at `input_micros_per_1m` and `output_micros_per_1m`, with no cache rates, tiers,
    /// multipliers or tool fees.
    pub fn new(input_micros_per_1m: u64, output_micros_per_1m: u64) -> Self {
        Self {
            input_micros_per_1m,
            output_micros_per_1m,
            ..Self::default()
        }
    }

    /// Sets [`cache_read_micros_per_1m`](Self::cache_read_micros_per_1m).
    pub fn with_cache_read(mut self, micros_per_1m: u64) -> Self {
        self.cache_read_micros_per_1m = Some(micros_per_1m);
        self
    }

    /// Sets [`cache_write_5m_micros_per_1m`](Self::cache_write_5m_micros_per_1m).
    pub fn with_cache_write_5m(mut self, micros_per_1m: u64) -> Self {
        self.cache_write_5m_micros_per_1m = Some(micros_per_1m);
        self
    }

    /// Sets [`cache_write_1h_micros_per_1m`](Self::cache_write_1h_micros_per_1m).
    pub fn with_cache_write_1h(mut self, micros_per_1m: u64) -> Self {
        self.cache_write_1h_micros_per_1m = Some(micros_per_1m);
        self
    }

    /// Sets [`cache_write_30m_micros_per_1m`](Self::cache_write_30m_micros_per_1m).
    pub fn with_cache_write_30m(mut self, micros_per_1m: u64) -> Self {
        self.cache_write_30m_micros_per_1m = Some(micros_per_1m);
        self
    }

    /// Sets [`cache_write_12h_micros_per_1m`](Self::cache_write_12h_micros_per_1m).
    pub fn with_cache_write_12h(mut self, micros_per_1m: u64) -> Self {
        self.cache_write_12h_micros_per_1m = Some(micros_per_1m);
        self
    }

    /// Sets [`long_context`](Self::long_context): calls with more than
    /// `threshold_input_tokens` input tokens are priced at `pricing`.
    pub fn with_long_context(mut self, threshold_input_tokens: u64, pricing: ModelPricing) -> Self {
        self.long_context = Some(Box::new(LongContextPricing::new(
            threshold_input_tokens,
            pricing,
        )));
        self
    }

    /// Adds a token-cost multiplier in parts per thousand under `key` (`speed:fast`,
    /// `tier:priority`, `geo:us`, ...). See
    /// [`multipliers_permille`](Self::multipliers_permille).
    pub fn with_multiplier(mut self, key: impl Into<String>, permille: u32) -> Self {
        self.multipliers_permille.insert(key.into(), permille);
        self
    }

    /// Adds a per-call fee in microdollars for the server-side tool `name`. See
    /// [`tool_call_micros`](Self::tool_call_micros).
    pub fn with_tool_call(mut self, name: impl Into<String>, micros: u64) -> Self {
        self.tool_call_micros.insert(name.into(), micros);
        self
    }

    /// Adds a [`time_windows`](Self::time_windows) multiplier.
    pub fn with_time_window(mut self, window: TimeWindow) -> Self {
        self.time_windows.push(window);
        self
    }

    /// Adds a [`scheduled`](Self::scheduled) change to `pricing` at `effective_from` (seconds
    /// since the Unix epoch; see [`ScheduledPricing::parse_utc`]).
    pub fn with_scheduled(mut self, effective_from: u64, pricing: ModelPricing) -> Self {
        self.scheduled
            .push(ScheduledPricing::new(effective_from, pricing));
        self
    }

    /// The pricing in effect at `unix_secs`: the latest [`scheduled`](Self::scheduled) change
    /// that has taken effect by then, else `self`.
    pub fn at(&self, unix_secs: u64) -> &ModelPricing {
        self.scheduled
            .iter()
            .filter(|change| change.effective_from <= unix_secs)
            .max_by_key(|change| change.effective_from)
            .map_or(self, |change| &change.pricing)
    }

    /// The [`time_windows`](Self::time_windows) multiplier at `unix_secs`, if a window covers
    /// it: the highest of those that do.
    fn window_permille(&self, unix_secs: u64) -> Option<u32> {
        self.time_windows
            .iter()
            .filter(|window| window.covers(unix_secs))
            .map(|window| window.permille)
            .max()
    }

    /// The token rates for a call with `input_tokens` total input tokens: the deepest
    /// [`long_context`](Self::long_context) tier whose threshold it exceeds, else `self`.
    pub fn rates_for(&self, input_tokens: u64) -> &ModelPricing {
        let mut rates = self;
        while let Some(tier) = rates
            .long_context
            .as_deref()
            .filter(|tier| input_tokens > tier.threshold_input_tokens)
        {
            rates = &tier.pricing;
        }
        rates
    }

    /// The multiplier for `dimension` (`speed`, `tier`, `geo` or `window`) at `value`, in parts per
    /// thousand, if one is set.
    fn multiplier(&self, dimension: &str, value: Option<&str>) -> Option<u32> {
        let value = value?;
        self.multipliers_permille
            .iter()
            .find_map(|(key, permille)| {
                let (dim, val) = key.split_once(':')?;
                (dim == dimension && val.eq_ignore_ascii_case(value)).then_some(*permille)
            })
    }

    /// The combined multiplier for `mode` as an exact fraction `(numerator, denominator)`.
    /// With at most four dimensions the denominator is at most 1e12 (1e15 with a time window).
    fn mode_factor(&self, mode: BillingMode<'_>) -> (u128, u128) {
        [
            self.multiplier("speed", mode.speed),
            self.multiplier("tier", mode.service_tier),
            self.multiplier("geo", mode.inference_geo),
            self.multiplier("window", mode.completion_window),
        ]
        .into_iter()
        .flatten()
        .fold((1, 1), |(num, den), permille| {
            (num.saturating_mul(u128::from(permille)), den * 1_000)
        })
    }

    /// The highest rate any input token can be billed at: plain, cache read or cache write.
    fn max_input_side_rate(&self) -> u64 {
        [
            Some(self.input_micros_per_1m),
            self.cache_read_micros_per_1m,
            self.cache_write_5m_micros_per_1m,
            self.cache_write_1h_micros_per_1m,
            self.cache_write_30m_micros_per_1m,
            self.cache_write_12h_micros_per_1m,
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0)
    }

    /// Flat rates that bound the cost of a call before it runs, for budget reservations.
    ///
    /// The result has no tiers, multipliers or cache rates: its input rate is the highest rate
    /// any input token could be billed at (plain, cache read or any cache write) and its
    /// output rate the highest output rate, taken over the base rates and every
    /// [`long_context`](Self::long_context) tier the call could reach, then scaled by the
    /// multipliers `mode` selects and the highest [`time_windows`](Self::time_windows)
    /// multiplier above 1000, and rounded up. A tier counts as reachable when
    /// `estimated_input_tokens` times [`ESTIMATE_HEADROOM`](Self::ESTIMATE_HEADROOM) exceeds
    /// its threshold. The pricing in effect now and every [`scheduled`](Self::scheduled)
    /// change still to come are all considered, and the dearest is kept, so a hold covers a
    /// call that runs past a price change. Tool fees are kept (the highest of each), so tool
    /// calls in the usage priced against the bound are still charged.
    ///
    /// Pricing a [`Usage`] of `estimated_input_tokens` input and the call's maximum output
    /// against the result gives the call's reservation.
    pub fn upper_bound(&self, estimated_input_tokens: u64, mode: BillingMode<'_>) -> ModelPricing {
        self.upper_bound_at(estimated_input_tokens, mode, now_unix_secs())
    }

    /// [`upper_bound`](Self::upper_bound) for a call made at `unix_secs` rather than now.
    pub fn upper_bound_at(
        &self,
        estimated_input_tokens: u64,
        mode: BillingMode<'_>,
        unix_secs: u64,
    ) -> ModelPricing {
        let upcoming = self
            .scheduled
            .iter()
            .filter(|change| change.effective_from > unix_secs)
            .map(|change| &change.pricing);
        let mut bound = Self::default();
        for pricing in std::iter::once(self.at(unix_secs)).chain(upcoming) {
            let one = pricing.flat_bound(estimated_input_tokens, mode);
            bound.input_micros_per_1m = bound.input_micros_per_1m.max(one.input_micros_per_1m);
            bound.output_micros_per_1m = bound.output_micros_per_1m.max(one.output_micros_per_1m);
            for (tool, fee) in one.tool_call_micros {
                let kept = bound.tool_call_micros.entry(tool).or_insert(0);
                *kept = (*kept).max(fee);
            }
        }
        bound
    }

    /// [`upper_bound`](Self::upper_bound) of this pricing alone, ignoring scheduled changes.
    fn flat_bound(&self, estimated_input_tokens: u64, mode: BillingMode<'_>) -> ModelPricing {
        let reach = estimated_input_tokens.saturating_mul(Self::ESTIMATE_HEADROOM);
        let (mut input, mut output) = (0u64, 0u64);
        let mut tier = Some(self);
        while let Some(rates) = tier {
            input = input.max(rates.max_input_side_rate());
            output = output.max(rates.output_micros_per_1m);
            tier = rates
                .long_context
                .as_deref()
                .filter(|lc| reach > lc.threshold_input_tokens)
                .map(|lc| &lc.pricing);
        }
        let (mut num, mut den) = self.mode_factor(mode);
        if let Some(window) = self
            .time_windows
            .iter()
            .map(|window| window.permille)
            .max()
            .filter(|&permille| permille > 1_000)
        {
            num = num.saturating_mul(u128::from(window));
            den *= 1_000;
        }
        let scale = |rate: u64| {
            u64::try_from(u128::from(rate).saturating_mul(num).div_ceil(den)).unwrap_or(u64::MAX)
        };
        let mut bound = Self::new(scale(input), scale(output));
        bound.tool_call_micros = self.tool_call_micros.clone();
        bound
    }
}

/// Token counts and cost for one call, as reported by the provider or estimated.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Usage {
    /// True when the provider explicitly returned token counts, including a genuine zero.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reported: bool,
    /// Only one count was supplied. Preserve which one, including an explicit zero.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub missing_input: bool,
    /// The provider reported input tokens but no output tokens.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub missing_output: bool,
    /// True when some quantity was estimated from request or generated content.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
    /// Total input tokens under **Total Input Semantics**:
    /// `uncached_input + cached_input_tokens + cache_write_tokens`
    /// (matching OpenAI, Gemini, and OpenTelemetry GenAI conventions).
    pub input_tokens: u64,
    /// Total billed output tokens under **Total Output Semantics**:
    /// `visible_output + reasoning_tokens`
    /// (matching OpenAI, Anthropic, and OpenTelemetry GenAI conventions;
    /// `reasoning_tokens` is a subset breakdown, never charged twice).
    pub output_tokens: u64,
    /// The part of `output_tokens` spent on reasoning, when the provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
    /// The part of `input_tokens` read from the prompt cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    /// All input tokens written to the prompt cache, whatever their TTL. A part of
    /// `input_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u64>,
    /// The part of `cache_write_tokens` written with a 5-minute TTL, when the provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_5m_tokens: Option<u64>,
    /// The part of `cache_write_tokens` written with a 1-hour TTL, when the provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h_tokens: Option<u64>,
    /// The part of `cache_write_tokens` written with a 30-minute TTL (OpenAI), when the
    /// provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_30m_tokens: Option<u64>,
    /// The part of `cache_write_tokens` written with a 12-hour TTL (OpenAI), when the provider
    /// reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_12h_tokens: Option<u64>,
    /// Billable server-side tool calls the provider ran during the call, by tool name
    /// (`web_search`, `web_fetch`, `code_execution`, `file_search`, ...), for example
    /// `{"web_search": 3}`. Priced with [`ModelPricing::tool_call_micros`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub server_tool_calls: BTreeMap<String, u64>,
    /// The service tier the provider reports it actually used, such as `standard`, `flex`,
    /// `priority` or `batch`. Selects `tier:` multipliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// The speed mode the provider reports it actually used, such as `fast` or `standard`.
    /// Selects `speed:` multipliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
    /// Where the provider reports it ran inference, such as `us` or `global`. Selects `geo:`
    /// multipliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    /// The completion window a background response ran in, such as `2h` or `8h`, when it was
    /// billed at that window's rate. Selects `window:` multipliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_window: Option<String>,
    /// Fixed-point USD in 1e-6 dollars (avoids f64 drift over 10M-row pipelines).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_microdollars: Option<u64>,
    /// Usage of each sampling step of the call, when the provider reports them (Anthropic
    /// `usage.iterations`): a server tool loop's turns, a compaction summary, or each model's
    /// attempt in a server-side refusal fallback chain.
    ///
    /// The top-level counts are the provider's own and can leave some of these out (Anthropic
    /// excludes compaction, and counts only the attempt that produced the message). When the
    /// iterations add up to at least the top-level counts, cost is the sum of their costs,
    /// each priced at its own model's rates (see
    /// [`estimate_cost_by_model`](Self::estimate_cost_by_model)).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iterations: Vec<UsageIteration>,
}

/// The usage of one sampling step within a call. See [`Usage::iterations`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UsageIteration {
    /// What the step was, as the provider names it. Anthropic: `message` (a model sampling
    /// turn, including a declined fallback attempt), `compaction` (a summary),
    /// `fallback_message` (the fallback model's attempt that produced the response) and
    /// `advisor_message` (an advisor tool sub-inference).
    pub kind: String,
    /// The model that ran the step, when the provider names one. Steps without one ran on the
    /// requested model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The step's token counts, under the same semantics as the call's.
    pub usage: Usage,
}

impl UsageIteration {
    /// A step of `kind` with `usage`, run on the requested model.
    pub fn new(kind: impl Into<String>, usage: Usage) -> Self {
        Self {
            kind: kind.into(),
            model: None,
            usage,
        }
    }

    /// Sets [`model`](Self::model).
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

impl Usage {
    /// Apply a cumulative provider update. Missing counts keep earlier observations.
    /// Cost is tracked separately since an estimate is not a provider receipt.
    pub fn merge_cumulative(&mut self, usage: &Self) {
        let u = self;
        if usage.reported || usage.total_tokens() > 0 {
            let previous = u.reported || u.total_tokens() > 0;
            if !usage.missing_input {
                u.input_tokens = usage.input_tokens;
            }
            if !usage.missing_output {
                u.output_tokens = usage.output_tokens;
            }
            u.missing_input = usage.missing_input && (!previous || u.missing_input);
            u.missing_output = usage.missing_output && (!previous || u.missing_output);
            u.reported |= usage.reported;
            u.estimated = usage.estimated;
        }
        if !usage.iterations.is_empty() {
            u.iterations.clone_from(&usage.iterations);
        }
        u.reasoning_tokens = usage.reasoning_tokens.or(u.reasoning_tokens);
        u.cached_input_tokens = usage.cached_input_tokens.or(u.cached_input_tokens);
        u.cache_write_tokens = usage.cache_write_tokens.or(u.cache_write_tokens);
        u.cache_write_5m_tokens = usage.cache_write_5m_tokens.or(u.cache_write_5m_tokens);
        u.cache_write_1h_tokens = usage.cache_write_1h_tokens.or(u.cache_write_1h_tokens);
        u.cache_write_30m_tokens = usage.cache_write_30m_tokens.or(u.cache_write_30m_tokens);
        u.cache_write_12h_tokens = usage.cache_write_12h_tokens.or(u.cache_write_12h_tokens);
        // Updates are cumulative. Replace reported counts without losing omitted tools.
        for (name, count) in &usage.server_tool_calls {
            u.server_tool_calls.insert(name.clone(), *count);
        }
        // How the call ran selects the price multipliers the estimate applies.
        for (slot, reported) in [
            (&mut u.speed, &usage.speed),
            (&mut u.service_tier, &usage.service_tier),
            (&mut u.inference_geo, &usage.inference_geo),
            (&mut u.completion_window, &usage.completion_window),
        ] {
            if reported.is_some() {
                slot.clone_from(reported);
            }
        }
    }

    /// True when no provider quantity or explicit price is available.
    pub fn missing(&self) -> bool {
        !self.reported && self.total_tokens() == 0 && self.cost_microdollars.is_none()
    }

    /// Record the presence of counts independently of their numeric values.
    pub fn mark_counts(&mut self, input: bool, output: bool) {
        self.reported = input || output;
        self.missing_input = !input && output;
        self.missing_output = input && !output;
    }

    /// Fill absent quantities while preserving explicit zeroes and known subtotals.
    pub fn estimate_missing(&mut self, input: u64, output: u64) {
        let both = self.missing();
        if both || self.missing_input {
            self.input_tokens = input.max(self.input_tokens);
            self.estimated = true;
        }
        if both || self.missing_output {
            self.output_tokens = output.max(self.output_tokens);
            self.estimated |= output != 0;
        }
    }

    /// `input_tokens + output_tokens`, saturating.
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Every token the call consumed: [`total_tokens`](Self::total_tokens), or the sum over
    /// [`iterations`](Self::iterations) when that is larger (a compaction summary or a
    /// declined fallback attempt is outside the top-level counts).
    pub fn billed_tokens(&self) -> u64 {
        self.total_tokens().max(self.iterations_total())
    }

    fn iterations_total(&self) -> u64 {
        self.iterations
            .iter()
            .map(|it| it.usage.total_tokens())
            .fold(0, u64::saturating_add)
    }

    /// Whether cost comes from the iterations: they exist and cover the top-level counts.
    fn prices_iterations(&self) -> bool {
        !self.iterations.is_empty() && self.iterations_total() >= self.total_tokens()
    }

    /// Computes cost rounded up to whole microdollars with saturating `u128` intermediates.
    /// Assumes Total Input Semantics (`input_tokens = uncached + cached_input + cache_write`).
    ///
    /// Applies `pricing`'s long-context tier, multipliers and tool fees as described on
    /// [`ModelPricing`]. Cache writes are priced per TTL: the 1-hour, 12-hour and 30-minute
    /// parts at their rates, and the rest of `cache_write_tokens` (5-minute or unattributed
    /// writes) at the 5-minute rate. When the parts add up to more than `cache_write_tokens`,
    /// the longer TTLs are counted first.
    ///
    /// When [`iterations`](Self::iterations) cover the top-level counts, each iteration is
    /// priced at `pricing` (with its own long-context tier) and the costs are added; see
    /// [`estimate_cost_by_model`](Self::estimate_cost_by_model) to price iterations run on
    /// other models at those models' rates.
    ///
    /// The call is priced at the rates in effect now, which suits a call that just ended; use
    /// [`estimate_cost_microdollars_at`](Self::estimate_cost_microdollars_at) for one made at
    /// another time.
    pub fn estimate_cost_microdollars(&self, pricing: &ModelPricing) -> u64 {
        self.estimate_cost_microdollars_at(pricing, now_unix_secs())
    }

    /// [`estimate_cost_microdollars`](Self::estimate_cost_microdollars) for a call made at
    /// `unix_secs` (seconds since the Unix epoch): the [`scheduled`](ModelPricing::scheduled)
    /// pricing and [`time_windows`](ModelPricing::time_windows) multiplier in effect then.
    pub fn estimate_cost_microdollars_at(&self, pricing: &ModelPricing, unix_secs: u64) -> u64 {
        self.estimate_cost_by_model_at(pricing, |_| None, unix_secs)
    }

    /// [`estimate_cost_microdollars`](Self::estimate_cost_microdollars), with each iteration
    /// that names a model priced at `price_of(model)` when that returns rates, and at
    /// `pricing` otherwise. Multipliers follow the call's billing mode at each iteration's
    /// rates; tool fees come from `pricing`.
    pub fn estimate_cost_by_model(
        &self,
        pricing: &ModelPricing,
        price_of: impl Fn(&str) -> Option<ModelPricing>,
    ) -> u64 {
        self.estimate_cost_by_model_at(pricing, price_of, now_unix_secs())
    }

    /// [`estimate_cost_by_model`](Self::estimate_cost_by_model) for a call made at `unix_secs`,
    /// with every model's rates taken as in effect then.
    pub fn estimate_cost_by_model_at(
        &self,
        pricing: &ModelPricing,
        price_of: impl Fn(&str) -> Option<ModelPricing>,
        unix_secs: u64,
    ) -> u64 {
        let mode = BillingMode::from(self);
        // In 1e-12 dollars, scaled by the multipliers. A product too large for `u128` clamps to
        // `u128::MAX`, which still divides to more than `u64::MAX` below and clamps correctly
        // however many multipliers apply.
        let at = |usage: &Usage, pricing: &ModelPricing| {
            let pricing = pricing.at(unix_secs);
            let (mut num, mut den) = pricing.mode_factor(mode);
            if let Some(window) = pricing.window_permille(unix_secs) {
                num = num.saturating_mul(u128::from(window));
                den *= 1_000;
            }
            usage
                .token_cost_scaled(pricing.rates_for(usage.input_tokens))
                .checked_mul(num)
                .map_or(u128::MAX, |scaled| scaled.div_ceil(den))
        };
        let scaled = if self.prices_iterations() {
            self.iterations
                .iter()
                .map(|it| match it.model.as_deref().and_then(&price_of) {
                    Some(own) => at(&it.usage, &own),
                    None => at(&it.usage, pricing),
                })
                .fold(0u128, u128::saturating_add)
        } else {
            at(self, pricing)
        };
        let pricing = pricing.at(unix_secs);
        // Round up once, at the accounting boundary, so a small positive charge cannot
        // disappear.
        let tokens = scaled.div_ceil(1_000_000);
        let tools = self
            .server_tool_calls
            .iter()
            .map(|(name, calls)| {
                let fee = pricing.tool_call_micros.get(name).copied().unwrap_or(0);
                u128::from(*calls) * u128::from(fee)
            })
            .fold(0u128, u128::saturating_add);
        u64::try_from(tokens.saturating_add(tools)).unwrap_or(u64::MAX)
    }

    /// Token cost at `rates` in 1e-12 dollars (tokens times microdollars per million).
    fn token_cost_scaled(&self, rates: &ModelPricing) -> u128 {
        let cached = self.cached_input_tokens.unwrap_or(0);
        let write_total = self.cache_write_tokens.unwrap_or_else(|| {
            [
                self.cache_write_5m_tokens,
                self.cache_write_1h_tokens,
                self.cache_write_30m_tokens,
                self.cache_write_12h_tokens,
            ]
            .into_iter()
            .flatten()
            .fold(0, u64::saturating_add)
        });
        let mut unattributed = write_total;
        let mut take = |part: Option<u64>| {
            let taken = part.unwrap_or(0).min(unattributed);
            unattributed -= taken;
            taken
        };
        let write_1h = take(self.cache_write_1h_tokens);
        let write_12h = take(self.cache_write_12h_tokens);
        let write_30m = take(self.cache_write_30m_tokens);
        let uncached_input = self
            .input_tokens
            .saturating_sub(cached)
            .saturating_sub(write_total);

        let input_rate = rates.input_micros_per_1m;
        let cache_read_rate = rates.cache_read_micros_per_1m.unwrap_or(input_rate);
        let write_5m_rate = rates
            .cache_write_5m_micros_per_1m
            .or(rates.cache_write_30m_micros_per_1m)
            .unwrap_or(input_rate);
        let write_1h_rate = rates.cache_write_1h_micros_per_1m.unwrap_or(write_5m_rate);
        let write_30m_rate = rates.cache_write_30m_micros_per_1m.unwrap_or(write_5m_rate);
        let write_12h_rate = rates
            .cache_write_12h_micros_per_1m
            .unwrap_or(write_30m_rate);

        let scaled = |tokens: u64, rate: u64| u128::from(tokens) * u128::from(rate);
        [
            scaled(uncached_input, input_rate),
            scaled(cached, cache_read_rate),
            scaled(unattributed, write_5m_rate),
            scaled(write_1h, write_1h_rate),
            scaled(write_30m, write_30m_rate),
            scaled(write_12h, write_12h_rate),
            scaled(self.output_tokens, rates.output_micros_per_1m),
        ]
        .into_iter()
        .fold(0, u128::saturating_add)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopLogProb {
    pub token: String,
    pub logprob: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogProb {
    pub token: String,
    pub logprob: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Vec<u8>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_logprobs: Vec<TopLogProb>,
}

/// Why the model stopped generating. Serialized in snake_case.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// The model finished its turn or hit a stop sequence.
    Stop,
    /// The output token limit was reached.
    Length,
    /// The model stopped to call tools.
    ToolCalls,
    /// A provider content filter blocked or truncated the output.
    ContentFilter,
    /// The model declined to answer for safety reasons (Anthropic `refusal`, OpenAI
    /// `refusal` output). Distinct from [`ContentFilter`](Self::ContentFilter), which is a
    /// filter outside the model. Details, when given, are in
    /// [`ResponseMeta::stop_details`].
    Refusal,
    /// The provider paused a long-running turn (Anthropic `pause_turn`); send the response
    /// back to continue it.
    PauseTurn,
    /// The provider stopped after summarizing the conversation (Anthropic `compaction`): the
    /// response to a [`CompactionRequest`](crate::CompactionRequest), or a pause requested by
    /// [`ContextEdit::Compact`](crate::ContextEdit::Compact). Keep the compaction block as
    /// described there and send the next request to continue.
    Compaction,
    /// The call was cancelled.
    Cancelled,
    /// The provider ended the response with an error.
    Error,
    /// The provider gave no reason, or one this version does not know.
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ResponseMeta {
    pub resolved_endpoint: String,
    pub resolved_protocol: String,
    pub resolved_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_response_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    pub total_latency_ms: u64,
    pub attempt_count: u32,
    #[serde(default)]
    pub replayed_from_vcr: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The provider's structured explanation of why generation stopped, verbatim, when it
    /// gives one (Anthropic `stop_details` on a refusal, for example).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_details: Option<Value>,
    /// The stop sequence that ended the response, when the provider says which one fired
    /// (Anthropic `stop_sequence`, also on Bedrock). On a stream it is set on the final
    /// [`StreamEvent::MessageEnd`](crate::StreamEvent::MessageEnd).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    /// Whether a server-side refusal fallback model produced the response instead of the
    /// requested one (Anthropic: a `fallback_message` entry in `usage.iterations`, which also
    /// marks turns routed straight to the fallback model). `resolved_model` names the model
    /// that answered.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub served_by_fallback: bool,
    /// The context edits the provider applied before the model read the prompt (Anthropic
    /// `context_management.applied_edits`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied_context_edits: Vec<AppliedContextEdit>,
    /// The thinking blocks of the request that the provider dropped, or let through although
    /// they failed the prefix check (Anthropic `input_transformations`). Log them to find what
    /// your code changed; see [`PrefixMismatchBehavior`](crate::PrefixMismatchBehavior). On a
    /// stream it is set on the final [`StreamEvent::MessageEnd`](crate::StreamEvent::MessageEnd).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_transformations: Vec<InputTransformation>,
    /// The rate-limit state the provider reported in this response's headers, when it sent
    /// any (Anthropic, OpenAI and compatible endpoints). Use it to slow down before the
    /// provider answers `429`. On a stream it is set on the final
    /// [`StreamEvent::MessageEnd`](crate::StreamEvent::MessageEnd).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_limits: Option<crate::RateLimits>,
}

/// One change the provider made to the input of a request, or an input it let through
/// although it should not have worked. See [`ResponseMeta::input_transformations`].
///
/// Serialized as the provider's own JSON object, with a `type` and, for the entries below, a
/// `path` and a `reason`. An entry of a type this version does not know is kept as it came, in
/// [`Other`](Self::Other); ignore one you don't recognize.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum InputTransformation {
    /// A thinking block was dropped before the model read it (`thinking_dropped`).
    ThinkingDropped {
        /// Where the block was in the request you sent, such as `messages.1.content.0`.
        path: String,
        /// Why: `prefix_binding_mismatch` (something before it changed; yours to fix),
        /// `model_binding_mismatch` (this model can't read the model's block that made it) or
        /// `organization_binding_mismatch` (another account made it). The last two are not
        /// yours to fix.
        reason: String,
    },
    /// A thinking block failed the prefix check but the model read it unchanged, and it is
    /// billed (`thinking_mismatch_allowed`). Only where
    /// [`ReasoningConfig::prefix_mismatch_behavior`](crate::ReasoningConfig::prefix_mismatch_behavior)
    /// is unset, on some models. Yours to fix.
    ThinkingMismatchAllowed {
        /// Where the block was in the request you sent.
        path: String,
        /// Why, as in [`ThinkingDropped`](Self::ThinkingDropped).
        reason: String,
    },
    /// An entry of another type, verbatim.
    Other(Value),
}

impl InputTransformation {
    /// The entry for a provider JSON object.
    pub fn from_value(value: Value) -> Self {
        let text = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_string);
        match (value.get("type").and_then(Value::as_str), text("path")) {
            (Some("thinking_dropped"), Some(path)) => Self::ThinkingDropped {
                path,
                reason: text("reason").unwrap_or_default(),
            },
            (Some("thinking_mismatch_allowed"), Some(path)) => Self::ThinkingMismatchAllowed {
                path,
                reason: text("reason").unwrap_or_default(),
            },
            _ => Self::Other(value),
        }
    }

    /// The provider's JSON object for the entry.
    pub fn to_value(&self) -> Value {
        match self {
            Self::ThinkingDropped { path, reason } => {
                serde_json::json!({"type": "thinking_dropped", "path": path, "reason": reason})
            }
            Self::ThinkingMismatchAllowed { path, reason } => serde_json::json!({
                "type": "thinking_mismatch_allowed", "path": path, "reason": reason
            }),
            Self::Other(value) => value.clone(),
        }
    }

    /// Whether the entry says the prefix check failed (`prefix_binding_mismatch`), which is
    /// the case your code can fix by keeping the conversation append-only.
    pub fn is_prefix_mismatch(&self) -> bool {
        matches!(
            self,
            Self::ThinkingDropped { reason, .. } | Self::ThinkingMismatchAllowed { reason, .. }
                if reason == "prefix_binding_mismatch"
        )
    }

    /// The path of the block, when the entry has one.
    pub fn path(&self) -> Option<&str> {
        match self {
            Self::ThinkingDropped { path, .. } | Self::ThinkingMismatchAllowed { path, .. } => {
                Some(path)
            }
            Self::Other(value) => value.get("path").and_then(Value::as_str),
        }
    }

    /// The entries of a provider `input_transformations` array, in order; empty for anything
    /// that is not an array.
    pub fn list_from_value(value: Option<&Value>) -> Vec<Self> {
        value
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .cloned()
            .map(Self::from_value)
            .collect()
    }
}

impl Serialize for InputTransformation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_value().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for InputTransformation {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Value::deserialize(deserializer).map(Self::from_value)
    }
}

/// One context edit a provider applied to a request. See
/// [`ResponseMeta::applied_context_edits`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AppliedContextEdit {
    /// The edit as the provider names it, such as `clear_tool_uses_20250919` or
    /// `clear_thinking_20251015`.
    pub kind: String,
    /// Input tokens the edit removed from the prompt.
    #[serde(default)]
    pub cleared_input_tokens: u64,
    /// Tool uses cleared, for tool-result clearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleared_tool_uses: Option<u64>,
    /// Assistant turns whose thinking was cleared, for thinking clearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleared_thinking_turns: Option<u64>,
}

impl AppliedContextEdit {
    /// An applied edit of `kind` that removed `cleared_input_tokens` input tokens.
    pub fn new(kind: impl Into<String>, cleared_input_tokens: u64) -> Self {
        Self {
            kind: kind.into(),
            cleared_input_tokens,
            cleared_tool_uses: None,
            cleared_thinking_turns: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ChatResponse {
    pub message: Message,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub meta: ResponseMeta,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logprobs: Vec<TokenLogProb>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<Value>,
}

impl ChatResponse {
    /// A response carrying `message`, with empty usage and metadata.
    pub fn new(message: Message, finish_reason: FinishReason) -> Self {
        Self {
            message,
            finish_reason,
            usage: Usage::default(),
            meta: ResponseMeta::default(),
            logprobs: Vec::new(),
            raw: None,
        }
    }

    pub fn text(&self) -> String {
        let mut out = String::new();
        for block in &self.message.content {
            if let ContentBlock::Text { text, .. } = block {
                out.push_str(text);
            }
        }
        out
    }

    pub fn reasoning_blocks(&self) -> Vec<&ReasoningBlock> {
        self.message
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Reasoning(r) => Some(r),
                _ => None,
            })
            .collect()
    }

    /// Returns any opaque server-side context compaction tokens emitted in this response.
    pub fn compaction_tokens(&self) -> Vec<&crate::OpaqueToken> {
        self.message
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Compaction { token } => Some(token),
                _ => None,
            })
            .collect()
    }

    pub fn reasoning_text(&self) -> Option<String> {
        let joined: String = self
            .reasoning_blocks()
            .into_iter()
            .filter_map(|r| r.text.clone().or_else(|| r.summary_text()))
            .collect::<Vec<_>>()
            .join("\n");
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    }

    pub fn tool_uses(&self) -> Vec<(&str, &str, &Value)> {
        self.message
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => Some((id.as_str(), name.as_str(), input)),
                _ => None,
            })
            .collect()
    }

    pub fn parse_json<T: DeserializeOwned>(&self) -> Result<T, LlmError> {
        let text = self.text();
        serde_json::from_str::<T>(&text).map_err(|err| LlmError::InvalidRequest {
            message: format!("failed to parse response text as JSON: {err}"),
            provenance: Box::new(crate::ErrorProvenance {
                endpoint: Some(self.meta.resolved_endpoint.clone()),
                model: Some(self.meta.resolved_model.clone()),
                provider_request_id: self.meta.provider_request_id.clone(),
                ..Default::default()
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claude_pricing() -> ModelPricing {
        ModelPricing {
            input_micros_per_1m: 3_000_000,
            output_micros_per_1m: 15_000_000,
            cache_read_micros_per_1m: Some(300_000),
            cache_write_5m_micros_per_1m: Some(3_750_000),
            cache_write_1h_micros_per_1m: Some(6_000_000),
            ..Default::default()
        }
    }

    #[test]
    fn mixed_ttl_cache_writes_are_priced_per_ttl() {
        let usage = Usage {
            input_tokens: 1_000,
            output_tokens: 0,
            cache_write_tokens: Some(1_000),
            cache_write_5m_tokens: Some(900),
            cache_write_1h_tokens: Some(100),
            ..Default::default()
        };
        // 900 * $3.75/M + 100 * $6.00/M = 3_375 + 600 microdollars.
        assert_eq!(usage.estimate_cost_microdollars(&claude_pricing()), 3_975);
    }

    #[test]
    fn unattributed_cache_writes_use_the_5m_rate() {
        let usage = Usage {
            input_tokens: 1_000,
            cache_write_tokens: Some(1_000),
            ..Default::default()
        };
        assert_eq!(usage.estimate_cost_microdollars(&claude_pricing()), 3_750);
    }

    #[test]
    fn cost_rounds_once_per_operation_and_preserves_zero() {
        let pricing = ModelPricing {
            input_micros_per_1m: 1,
            output_micros_per_1m: 1,
            ..Default::default()
        };
        let mut usage = Usage::default();
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 0);
        usage.input_tokens = 1;
        usage.output_tokens = 1;
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 1);
        usage.output_tokens = 1_000_000;
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 2);
    }

    #[test]
    fn cost_math_saturates_instead_of_overflowing() {
        let pricing = ModelPricing {
            input_micros_per_1m: u64::MAX,
            output_micros_per_1m: u64::MAX,
            cache_read_micros_per_1m: Some(u64::MAX),
            cache_write_5m_micros_per_1m: Some(u64::MAX),
            cache_write_1h_micros_per_1m: Some(u64::MAX),
            cache_write_30m_micros_per_1m: Some(u64::MAX),
            cache_write_12h_micros_per_1m: Some(u64::MAX),
            multipliers_permille: BTreeMap::from([("speed:fast".into(), u32::MAX)]),
            tool_call_micros: BTreeMap::from([("web_search".into(), u64::MAX)]),
            ..Default::default()
        };
        let usage = Usage {
            input_tokens: u64::MAX,
            output_tokens: u64::MAX,
            cached_input_tokens: Some(u64::MAX / 4),
            cache_write_tokens: Some(u64::MAX / 4),
            cache_write_1h_tokens: Some(u64::MAX / 8),
            cache_write_12h_tokens: Some(u64::MAX / 8),
            server_tool_calls: BTreeMap::from([("web_search".into(), u64::MAX)]),
            speed: Some("fast".into()),
            ..Default::default()
        };
        assert_eq!(usage.estimate_cost_microdollars(&pricing), u64::MAX);
        let bound = pricing.upper_bound(u64::MAX, BillingMode::from(&usage));
        assert_eq!(bound.input_micros_per_1m, u64::MAX);
        assert_eq!(bound.output_micros_per_1m, u64::MAX);
    }

    /// OpenAI GPT-6.2-sol: $2 / $10, cached $0.10, writes $2.50 (30m) / $5 (12h), and a
    /// >272K tier at $4 / $15, cached $0.20, writes $5 / $10.
    fn sol_pricing() -> ModelPricing {
        ModelPricing::new(2_000_000, 10_000_000)
            .with_cache_read(100_000)
            .with_cache_write_30m(2_500_000)
            .with_cache_write_12h(5_000_000)
            .with_long_context(
                272_000,
                ModelPricing::new(4_000_000, 15_000_000)
                    .with_cache_read(200_000)
                    .with_cache_write_30m(5_000_000)
                    .with_cache_write_12h(10_000_000),
            )
            .with_multiplier("tier:flex", 500)
            .with_multiplier("tier:priority", 2_000)
    }

    fn tokens(input: u64, output: u64) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            ..Default::default()
        }
    }

    #[test]
    fn utc_times_parse_and_format_strictly() {
        let new_year = ScheduledPricing::parse_utc("2027-01-01T00:00:00Z").unwrap();
        assert_eq!(new_year, 1_798_761_600);
        assert_eq!(ScheduledPricing::parse_utc("2027-01-01"), Some(new_year));
        assert_eq!(
            ScheduledPricing::parse_utc("2028-02-29T23:59:59Z"),
            Some(1_835_481_599)
        );
        assert_eq!(ScheduledPricing::parse_utc("1970-01-01T00:00:00Z"), Some(0));
        for bad in [
            "2027-01-01T00:00:00",
            "2027-01-01T00:00:00+00:00",
            "2027-01-01T24:00:00Z",
            "2027-1-01",
            "2027-02-29",
            "2027-13-01",
            "1969-12-31",
            "2027-01-01T00:00Z",
            "",
        ] {
            assert_eq!(ScheduledPricing::parse_utc(bad), None, "{bad}");
        }
        for secs in [0, 951_868_799, new_year, 1_835_481_599, 253_402_300_799] {
            let text = utc_seconds::format(secs);
            assert_eq!(ScheduledPricing::parse_utc(&text), Some(secs), "{text}");
        }
        assert_eq!(utc_seconds::format(new_year), "2027-01-01T00:00:00Z");
    }

    fn doubling_on_new_year() -> ModelPricing {
        let new_year = ScheduledPricing::parse_utc("2027-01-01").unwrap();
        ModelPricing::new(750_000, 3_750_000)
            .with_cache_read(75_000)
            .with_multiplier("tier:flex", 500)
            .with_scheduled(
                new_year,
                ModelPricing::new(1_500_000, 7_500_000)
                    .with_cache_read(150_000)
                    .with_multiplier("tier:flex", 500),
            )
    }

    #[test]
    fn scheduled_prices_apply_from_their_instant() {
        let pricing = doubling_on_new_year();
        let new_year = 1_798_761_600;
        let usage = tokens(1_000_000, 1_000_000);
        assert_eq!(
            usage.estimate_cost_microdollars_at(&pricing, new_year - 1),
            4_500_000
        );
        assert_eq!(
            usage.estimate_cost_microdollars_at(&pricing, new_year),
            9_000_000
        );
        let mut flex = usage.clone();
        flex.service_tier = Some("flex".into());
        assert_eq!(
            flex.estimate_cost_microdollars_at(&pricing, new_year),
            4_500_000
        );
        // The latest change in effect wins, whatever the order they were added in.
        let later = pricing
            .clone()
            .with_scheduled(new_year + 86_400, ModelPricing::new(1, 1));
        let mut reordered = later.clone();
        reordered.scheduled.reverse();
        for p in [&later, &reordered] {
            assert_eq!(p.at(new_year + 86_400).input_micros_per_1m, 1);
            assert_eq!(p.at(new_year).input_micros_per_1m, 1_500_000);
            assert_eq!(p.at(0).input_micros_per_1m, 750_000);
        }
    }

    #[test]
    fn holds_take_the_dearest_price_still_to_come() {
        let pricing = doubling_on_new_year();
        let new_year = 1_798_761_600;
        let mode = BillingMode::default();
        let before = pricing.upper_bound_at(1_000, mode, new_year - 1);
        assert_eq!(
            (before.input_micros_per_1m, before.output_micros_per_1m),
            (1_500_000, 7_500_000)
        );
        // A cut later on does not lower the hold before it.
        let cut = ModelPricing::new(1_000_000, 4_000_000)
            .with_tool_call("web_search", 10_000)
            .with_scheduled(new_year, ModelPricing::new(500_000, 2_000_000));
        let bound = cut.upper_bound_at(1_000, mode, new_year - 1);
        assert_eq!(
            (bound.input_micros_per_1m, bound.output_micros_per_1m),
            (1_000_000, 4_000_000)
        );
        assert_eq!(bound.tool_call_micros.get("web_search"), Some(&10_000));
        // Once a change has passed, the superseded prices no longer count.
        let after = cut.upper_bound_at(1_000, mode, new_year);
        assert_eq!(after.input_micros_per_1m, 500_000);
        assert!(after.tool_call_micros.is_empty());
    }

    #[test]
    fn time_windows_price_by_the_hour_of_the_week() {
        // Half price on weekends and outside 08:00-18:00 UTC on weekdays.
        let weekdays = [1, 2, 3, 4, 5];
        let pricing = ModelPricing::new(1_000_000, 1_000_000)
            .with_time_window(TimeWindow::new([6, 7], 0, 24, 500))
            .with_time_window(TimeWindow::new(weekdays, 0, 8, 500))
            .with_time_window(TimeWindow::new(weekdays, 18, 24, 500));
        // 2027-01-01 is a Friday.
        let friday = 1_798_761_600;
        let at = |hours: u64| {
            tokens(1_000_000, 0).estimate_cost_microdollars_at(&pricing, friday + hours * 3_600)
        };
        assert_eq!(at(7), 500_000);
        assert_eq!(at(8), 1_000_000);
        assert_eq!(at(17), 1_000_000);
        assert_eq!(at(18), 500_000);
        assert_eq!(at(24 + 12), 500_000, "Saturday noon");
        assert_eq!(at(3 * 24 + 12), 1_000_000, "Monday noon");
        // Discounts never lower a hold; a surcharge raises it.
        let bound = pricing.upper_bound_at(1, BillingMode::default(), friday);
        assert_eq!(bound.input_micros_per_1m, 1_000_000);
        let surcharged = pricing.with_time_window(TimeWindow::new([1], 0, 1, 1_500));
        let bound = surcharged.upper_bound_at(1, BillingMode::default(), friday);
        assert_eq!(bound.input_micros_per_1m, 1_500_000);
    }

    #[test]
    fn schedules_and_windows_are_optional_on_the_wire() {
        let old = r#"{"input_micros_per_1m":1,"output_micros_per_1m":2}"#;
        let pricing: ModelPricing = serde_json::from_str(old).unwrap();
        assert!(pricing.scheduled.is_empty() && pricing.time_windows.is_empty());
        assert_eq!(serde_json::to_string(&pricing).unwrap(), old);

        let pricing = doubling_on_new_year().with_time_window(TimeWindow::new([6, 7], 0, 24, 500));
        let json = serde_json::to_value(&pricing).unwrap();
        assert_eq!(
            json["scheduled"][0]["effective_from"],
            "2027-01-01T00:00:00Z"
        );
        assert_eq!(
            json["time_windows"][0]["weekdays"],
            serde_json::json!([6, 7])
        );
        let back: ModelPricing = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back, pricing);

        let mut bad = json;
        bad["scheduled"][0]["effective_from"] = "next year".into();
        assert!(serde_json::from_value::<ModelPricing>(bad).is_err());
    }

    #[test]
    fn long_context_tier_starts_one_token_past_the_threshold() {
        let pricing = sol_pricing();
        // Exactly at the threshold: base rates. 272_000 * $2 + 1_000 * $10.
        assert_eq!(
            tokens(272_000, 1_000).estimate_cost_microdollars(&pricing),
            544_000 + 10_000
        );
        // One token over: the whole call at the tier. 272_001 * $4 + 1_000 * $15.
        assert_eq!(
            tokens(272_001, 1_000).estimate_cost_microdollars(&pricing),
            1_088_004 + 15_000
        );
        assert!(std::ptr::eq(pricing.rates_for(272_000), &pricing));
        assert_eq!(pricing.rates_for(272_001).input_micros_per_1m, 4_000_000);
    }

    #[test]
    fn long_context_tier_prices_cache_reads_and_writes_at_tier_rates() {
        let usage = Usage {
            input_tokens: 400_000,
            cached_input_tokens: Some(100_000),
            cache_write_tokens: Some(100_000),
            cache_write_12h_tokens: Some(100_000),
            ..Default::default()
        };
        // 200K uncached * $4 + 100K cached * $0.20 + 100K 12h writes * $10.
        assert_eq!(
            usage.estimate_cost_microdollars(&sol_pricing()),
            800_000 + 20_000 + 1_000_000
        );
    }

    #[test]
    fn haiku_style_prompt_length_tier_applies_to_output_too() {
        let pricing = ModelPricing::new(100_000, 500_000)
            .with_long_context(100_000, ModelPricing::new(500_000, 2_500_000));
        assert_eq!(
            tokens(100_000, 1_000_000).estimate_cost_microdollars(&pricing),
            10_000 + 500_000
        );
        assert_eq!(
            tokens(100_001, 1_000_000).estimate_cost_microdollars(&pricing),
            50_001 + 2_500_000
        );
    }

    #[test]
    fn nested_tiers_pick_the_deepest_threshold_crossed() {
        let pricing = ModelPricing::new(1_000_000, 1_000_000).with_long_context(
            10,
            ModelPricing::new(2_000_000, 2_000_000)
                .with_long_context(20, ModelPricing::new(3_000_000, 3_000_000)),
        );
        assert_eq!(pricing.rates_for(10).input_micros_per_1m, 1_000_000);
        assert_eq!(pricing.rates_for(11).input_micros_per_1m, 2_000_000);
        assert_eq!(pricing.rates_for(21).input_micros_per_1m, 3_000_000);
    }

    #[test]
    fn openai_30m_and_12h_writes_use_their_rates() {
        let usage = Usage {
            input_tokens: 250_000,
            cache_write_tokens: Some(150_000),
            cache_write_30m_tokens: Some(100_000),
            cache_write_12h_tokens: Some(50_000),
            ..Default::default()
        };
        // Under the 272K tier: 100K uncached * $2 + 100K * $2.50 + 50K * $5.
        assert_eq!(
            usage.estimate_cost_microdollars(&sol_pricing()),
            200_000 + 250_000 + 250_000
        );
    }

    #[test]
    fn unattributed_writes_use_the_default_ttl_rate() {
        let usage = Usage {
            input_tokens: 1_000,
            cache_write_tokens: Some(1_000),
            ..Default::default()
        };
        // OpenAI has no 5-minute rate, so an unattributed write is a 30-minute write.
        assert_eq!(usage.estimate_cost_microdollars(&sol_pricing()), 2_500);
        // Anthropic: the 5-minute rate.
        assert_eq!(usage.estimate_cost_microdollars(&claude_pricing()), 3_750);
        // No write rates at all: the input rate.
        let plain = ModelPricing::new(2_000_000, 0);
        assert_eq!(usage.estimate_cost_microdollars(&plain), 2_000);
    }

    #[test]
    fn ttl_parts_beyond_the_reported_total_count_longest_first() {
        let usage = Usage {
            input_tokens: 1_000,
            cache_write_tokens: Some(1_000),
            cache_write_30m_tokens: Some(1_000),
            cache_write_12h_tokens: Some(600),
            ..Default::default()
        };
        // 600 * $5 (12h) + 400 * $2.50 (30m); never more than the 1,000 written.
        assert_eq!(
            usage.estimate_cost_microdollars(&sol_pricing()),
            3_000 + 1_000
        );
    }

    #[test]
    fn multipliers_compose_and_match_reported_mode() {
        let pricing = ModelPricing::new(4_000_000, 20_000_000)
            .with_multiplier("speed:fast", 2_000)
            .with_multiplier("geo:us", 1_100)
            .with_multiplier("tier:priority", 1_500);
        let mut usage = tokens(1_000_000, 0);
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 4_000_000);
        usage.speed = Some("fast".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 8_000_000);
        usage.inference_geo = Some("US".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 8_800_000);
        usage.service_tier = Some("priority".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 13_200_000);
        // A value with no key is a 1x multiplier.
        usage.service_tier = Some("standard".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 8_800_000);
    }

    #[test]
    fn completion_windows_discount_reported_usage_but_not_holds() {
        let pricing = ModelPricing::new(4_000_000, 20_000_000)
            .with_multiplier("window:2h", 700)
            .with_multiplier("window:8h", 600)
            .with_multiplier("speed:fast", 2_000)
            .with_multiplier("geo:us", 1_100)
            .with_multiplier("tier:priority", 1_500);
        let mut usage = tokens(1_000_000, 100_000);
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 6_000_000);
        usage.completion_window = Some("8h".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 3_600_000);
        usage.completion_window = Some("2h".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 4_200_000);
        usage.completion_window = Some("soonest".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 6_000_000);
        // All four dimensions compose: 6 * 2 * 1.1 * 1.5 * 0.7.
        usage.completion_window = Some("2h".into());
        usage.speed = Some("fast".into());
        usage.inference_geo = Some("us".into());
        usage.service_tier = Some("priority".into());
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 13_860_000);
        // A request's window does not lower the bound a hold is priced at.
        let request = ChatRequest::new("m", Vec::new()).with_background(
            crate::BackgroundOptions::new()
                .with_completion_window(crate::CompletionWindow::EightHours),
        );
        let bound = pricing.upper_bound(0, BillingMode::from(&request));
        assert_eq!(bound.input_micros_per_1m, 4_000_000);
    }

    #[test]
    fn multiplied_cost_rounds_up_once() {
        let pricing = ModelPricing::new(1, 0)
            .with_multiplier("geo:us", 1_100)
            .with_multiplier("speed:fast", 2_000);
        let mut usage = tokens(1, 0);
        usage.speed = Some("fast".into());
        usage.inference_geo = Some("us".into());
        // 1 token at 1 micro/1M is 1e-6 microdollars; times 2.2 still rounds up to 1.
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 1);
        // 1M tokens at 1 micro/1M times 2.2 is exactly 2.2, which rounds up to 3.
        usage.input_tokens = 1_000_000;
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 3);
    }

    #[test]
    fn flex_discount_and_tier_compose() {
        let mut usage = tokens(300_000, 0);
        usage.service_tier = Some("flex".into());
        // Long-context tier ($4) at half price.
        assert_eq!(usage.estimate_cost_microdollars(&sol_pricing()), 600_000);
    }

    #[test]
    fn tool_fees_are_charged_per_call_without_multipliers() {
        let pricing = ModelPricing::new(1_000_000, 0)
            .with_tool_call("web_search", 10_000)
            .with_multiplier("speed:fast", 2_000);
        let mut usage = tokens(1_000, 0);
        usage.speed = Some("fast".into());
        usage.server_tool_calls.insert("web_search".into(), 3);
        usage.server_tool_calls.insert("unpriced_tool".into(), 5);
        // 1K tokens * $1 * 2 + 3 searches * $0.01; the unpriced tool is free.
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 2_000 + 30_000);
    }

    #[test]
    fn upper_bound_covers_cache_writes_tiers_and_requested_mode() {
        let pricing = sol_pricing();
        // Well under half the threshold: base rates, highest input-side rate is the 12h write.
        let low = pricing.upper_bound(100_000, BillingMode::default());
        assert_eq!(low.input_micros_per_1m, 5_000_000);
        assert_eq!(low.output_micros_per_1m, 10_000_000);
        assert!(low.long_context.is_none() && low.multipliers_permille.is_empty());
        // Exactly half the threshold cannot cross it even at the headroom; one more can.
        assert_eq!(
            pricing
                .upper_bound(136_000, BillingMode::default())
                .output_micros_per_1m,
            10_000_000
        );
        let high = pricing.upper_bound(136_001, BillingMode::default());
        assert_eq!(high.input_micros_per_1m, 10_000_000);
        assert_eq!(high.output_micros_per_1m, 15_000_000);
        // A requested priority tier scales the bound.
        let mut request = ChatRequest::new("gpt-6.2-sol", Vec::new());
        request.service_tier = Some("priority".into());
        let priority = pricing.upper_bound(136_001, BillingMode::from(&request));
        assert_eq!(priority.input_micros_per_1m, 20_000_000);
        assert_eq!(priority.output_micros_per_1m, 30_000_000);
        // Every usage under the bound costs no more than the bound's price for it.
        let usage = Usage {
            input_tokens: 272_001,
            output_tokens: 1_000,
            cache_write_tokens: Some(272_001),
            cache_write_12h_tokens: Some(272_001),
            service_tier: Some("priority".into()),
            ..Default::default()
        };
        assert!(
            usage.estimate_cost_microdollars(&pricing)
                <= tokens(272_001, 1_000).estimate_cost_microdollars(&priority)
        );
    }

    #[test]
    fn upper_bound_keeps_tool_fees() {
        let pricing = ModelPricing::new(1, 1).with_tool_call("web_search", 10_000);
        let bound = pricing.upper_bound(0, BillingMode::default());
        let mut usage = tokens(0, 0);
        usage.server_tool_calls.insert("web_search".into(), 2);
        assert_eq!(usage.estimate_cost_microdollars(&bound), 20_000);
    }

    #[test]
    fn pricing_and_usage_round_trip_through_json() {
        let pricing = sol_pricing().with_tool_call("web_search", 10_000);
        let json = serde_json::to_value(&pricing).unwrap();
        assert_eq!(json["long_context"]["threshold_input_tokens"], 272_000);
        assert_eq!(json["multipliers_permille"]["tier:flex"], 500);
        assert_eq!(
            serde_json::from_value::<ModelPricing>(json).unwrap(),
            pricing
        );
        // Old snapshots without the new fields still parse.
        let old: ModelPricing =
            serde_json::from_str(r#"{"input_micros_per_1m":1,"output_micros_per_1m":2}"#).unwrap();
        assert_eq!(old, ModelPricing::new(1, 2));
        let mut usage = tokens(1, 2);
        usage.server_tool_calls.insert("web_search".into(), 1);
        usage.service_tier = Some("flex".into());
        let back: Usage = serde_json::from_value(serde_json::to_value(&usage).unwrap()).unwrap();
        assert_eq!(back, usage);
        assert_eq!(
            serde_json::to_value(Usage::default()).unwrap(),
            serde_json::json!({"input_tokens": 0, "output_tokens": 0})
        );
    }

    fn iteration(kind: &str, model: Option<&str>, input: u64, output: u64) -> UsageIteration {
        let mut it = UsageIteration::new(kind, tokens(input, output));
        it.model = model.map(str::to_string);
        it
    }

    #[test]
    fn compaction_iterations_outside_the_top_level_counts_are_billed() {
        // Anthropic reports the message iteration at the top level and the summary only in
        // `iterations`.
        let mut usage = tokens(23_000, 1_000);
        usage.iterations = vec![
            iteration("compaction", None, 180_000, 3_500),
            iteration("message", None, 23_000, 1_000),
        ];
        // (203_000 * $3 + 4_500 * $15) per million.
        assert_eq!(
            usage.estimate_cost_microdollars(&claude_pricing()),
            609_000 + 67_500
        );
        assert_eq!(usage.billed_tokens(), 207_500);
        assert_eq!(usage.total_tokens(), 24_000);
        // An on-demand summary has zero top-level counts.
        let mut summary = tokens(0, 0);
        summary.iterations = vec![iteration("compaction", None, 1_000_000, 0)];
        assert_eq!(
            summary.estimate_cost_microdollars(&claude_pricing()),
            3_000_000
        );
    }

    #[test]
    fn iterations_on_other_models_take_those_models_prices_at_the_call_time() {
        let new_year = ScheduledPricing::parse_utc("2027-01-01").unwrap();
        let mut usage = tokens(1_000_000, 0);
        usage.iterations = vec![
            iteration("compaction", None, 1_000_000, 0),
            iteration("message", Some("flash"), 1_000_000, 0),
        ];
        let own = ModelPricing::new(1_000_000, 0);
        let price_of = |m: &str| (m == "flash").then(doubling_on_new_year);
        assert_eq!(
            usage.estimate_cost_by_model_at(&own, price_of, new_year - 1),
            1_000_000 + 750_000
        );
        assert_eq!(
            usage.estimate_cost_by_model_at(&own, price_of, new_year),
            1_000_000 + 1_500_000
        );
    }

    #[test]
    fn each_iteration_gets_its_own_long_context_tier() {
        let pricing = ModelPricing::new(1_000_000, 0)
            .with_long_context(100_000, ModelPricing::new(5_000_000, 0));
        let mut usage = tokens(50_000, 0);
        usage.iterations = vec![
            iteration("compaction", None, 150_000, 0),
            iteration("message", None, 50_000, 0),
        ];
        // The summary crossed the tier; the turn after it did not.
        assert_eq!(usage.estimate_cost_microdollars(&pricing), 750_000 + 50_000);
    }

    #[test]
    fn fallback_attempts_are_priced_at_each_models_rates() {
        let requested = ModelPricing::new(10_000_000, 50_000_000);
        let fallback = ModelPricing::new(5_000_000, 25_000_000);
        let mut usage = tokens(412, 264);
        usage.iterations = vec![
            iteration("message", Some("claude-fable-5"), 535, 0),
            iteration("fallback_message", Some("claude-opus-4-8"), 412, 264),
        ];
        let price_of = |m: &str| (m == "claude-opus-4-8").then(|| fallback.clone());
        // 535 * $10/M + 412 * $5/M + 264 * $25/M.
        assert_eq!(
            usage.estimate_cost_by_model(&requested, price_of),
            5_350 + 2_060 + 6_600
        );
        // Without per-model rates every attempt is priced at the requested model's.
        assert_eq!(
            usage.estimate_cost_microdollars(&requested),
            5_350 + 4_120 + 13_200
        );
    }

    #[test]
    fn iterations_that_do_not_cover_the_top_level_counts_are_ignored() {
        let mut usage = tokens(10_000, 1_000);
        usage.iterations = vec![iteration("message", None, 10, 1)];
        assert_eq!(
            usage.estimate_cost_microdollars(&claude_pricing()),
            tokens(10_000, 1_000).estimate_cost_microdollars(&claude_pricing())
        );
        assert_eq!(usage.billed_tokens(), 11_000);
    }

    #[test]
    fn iterations_and_fallback_metadata_round_trip_through_json() {
        let mut usage = tokens(1, 2);
        usage.iterations = vec![iteration("fallback_message", Some("m"), 1, 2)];
        let back: Usage = serde_json::from_value(serde_json::to_value(&usage).unwrap()).unwrap();
        assert_eq!(back, usage);
        let mut meta = ResponseMeta {
            served_by_fallback: true,
            ..ResponseMeta::default()
        };
        let mut edit = AppliedContextEdit::new("clear_tool_uses_20250919", 50_000);
        edit.cleared_tool_uses = Some(8);
        meta.applied_context_edits.push(edit);
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(json["applied_context_edits"][0]["cleared_tool_uses"], 8);
        assert_eq!(serde_json::from_value::<ResponseMeta>(json).unwrap(), meta);
        // Older metadata without the fields still parses.
        let old: ResponseMeta = serde_json::from_value(serde_json::json!({
            "resolved_endpoint": "e", "resolved_protocol": "p", "resolved_model": "m",
            "total_latency_ms": 1, "attempt_count": 1
        }))
        .unwrap();
        assert!(!old.served_by_fallback && old.applied_context_edits.is_empty());
    }
}
