//! The model catalog: capabilities, prices and aliases for known models.
//!
//! The client uses a [`Catalog`] to price calls for budget reservations, to rank endpoints by
//! cost, to fill in capability metadata on discovered models, and to decide which endpoints
//! serve a model when an endpoint cannot list its models. [`Catalog::builtin`] ships a curated
//! set of models; catalogs can also be built from a `models.dev` dump
//! ([`parse_models_dev_catalog`]) or from a snapshot signed with Ed25519 and checked with
//! [`verify_catalog`]. Prices are in microdollars (1e-6 USD) per million tokens.

use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{ED25519, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use connectllm_core::{
    BatchCapabilities, CapabilityLevel, LlmError, LocalModelInstance, ModelCapabilities,
    ModelPricing, ScheduledPricing, TimeWindow,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The date the built-in catalog was last reviewed against the providers' pricing and model
/// pages. A test fails once any current built-in entry was checked more than 120 days before
/// it, so bump it, with the entries, on each review.
pub const CATALOG_REVIEWED: &str = "2026-12-28";

/// One model in a [`Catalog`]. Field names are the snapshot's JSON format.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CatalogModelEntry {
    /// The model id sent to the provider, for example `gpt-5.4`.
    pub id: String,
    /// Other names that resolve to this model, for example `smart-general` or
    /// `openrouter/gpt-5.4`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Who serves the model: `openai`, `anthropic`, `gemini`, `bedrock`, a `models.dev`
    /// provider id, or a local endpoint id. When an endpoint cannot list its models, smart
    /// routing treats it as serving the families its wire protocol speaks.
    pub provider_family: String,
    /// What the model supports: context window, output limit, tools, structured output and
    /// so on.
    pub capabilities: ModelCapabilities,
    /// `None` when the source gave no price. Unpriced models are never treated as free: a
    /// budget cap fails closed on them unless a fallback price is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<ModelPricing>,
    /// Whether the provider offers zero data retention for this model. Informational: routing
    /// uses the endpoint's `zdr` flag, not this one.
    pub zdr: bool,
    /// Whether the provider has deprecated the model. Informational.
    #[serde(default)]
    pub deprecated: bool,
    /// When the entry was last checked against its source: a date such as `2026-12-01`, or
    /// `live` / `hf_cache` for entries added from discovery.
    pub checked_at: String,
    /// Where the entry's facts come from: a pricing page, `https://models.dev/api.json`, or a
    /// `local://` / `hf-cache://` URL for discovered models.
    pub source_url: String,
}

impl CatalogModelEntry {
    /// An entry for `id` in `provider_family` with the given capabilities and nothing else
    /// known: no aliases, no price, not ZDR, not deprecated.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        provider_family: impl Into<String>,
        capabilities: ModelCapabilities,
    ) -> Self {
        Self {
            id: id.into(),
            aliases: Vec::new(),
            provider_family: provider_family.into(),
            capabilities,
            pricing: None,
            zdr: false,
            deprecated: false,
            checked_at: String::new(),
            source_url: String::new(),
        }
    }

    /// Sets [`aliases`](Self::aliases).
    #[must_use]
    pub fn with_aliases<I, S>(mut self, aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.aliases = aliases.into_iter().map(Into::into).collect();
        self
    }

    /// Sets [`pricing`](Self::pricing).
    #[must_use]
    pub fn with_pricing(mut self, pricing: ModelPricing) -> Self {
        self.pricing = Some(pricing);
        self
    }

    /// Sets [`zdr`](Self::zdr).
    #[must_use]
    pub fn with_zdr(mut self, zdr: bool) -> Self {
        self.zdr = zdr;
        self
    }

    /// Sets [`deprecated`](Self::deprecated).
    #[must_use]
    pub fn with_deprecated(mut self, deprecated: bool) -> Self {
        self.deprecated = deprecated;
        self
    }

    /// Sets [`checked_at`](Self::checked_at).
    #[must_use]
    pub fn with_checked_at(mut self, checked_at: impl Into<String>) -> Self {
        self.checked_at = checked_at.into();
        self
    }

    /// Sets [`source_url`](Self::source_url).
    #[must_use]
    pub fn with_source_url(mut self, source_url: impl Into<String>) -> Self {
        self.source_url = source_url.into();
        self
    }
}

/// A serializable catalog, the payload that [`sign_catalog`] signs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogSnapshot {
    /// Format version; this version writes `1`. It is not checked when reading.
    pub schema_version: u32,
    /// When the snapshot was produced (free-form; RFC 3339 by convention).
    pub generated_at: String,
    /// The models, keyed by id.
    pub models: BTreeMap<String, CatalogModelEntry>,
}

/// A [`CatalogSnapshot`] with an Ed25519 signature over its exact JSON text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedCatalogEnvelope {
    /// The signer's key id, used in error messages. It does not select the verification key;
    /// the caller passes that to [`verify_catalog`].
    pub key_id: String,
    /// The snapshot as pretty-printed JSON; the signature covers these bytes.
    pub payload_json: String,
    /// The Ed25519 signature over `payload_json`, in standard base64.
    pub signature_b64: String,
}

/// Generates a new Ed25519 key pair for signing catalogs. Returns the private key as a PKCS#8
/// document and the 32-byte raw public key. Keep the private key secret; distribute the public
/// key with the clients that call [`verify_catalog`].
///
/// # Errors
///
/// [`LlmError::InvalidRequest`] if the system random source or key encoding fails.
pub fn generate_ed25519_keypair_pkcs8() -> Result<(Vec<u8>, Vec<u8>), LlmError> {
    let rng = SystemRandom::new();
    let doc = Ed25519KeyPair::generate_pkcs8(&rng)
        .map_err(|_| LlmError::invalid_request("failed generating Ed25519 PKCS8 keypair"))?;
    let pair = Ed25519KeyPair::from_pkcs8(doc.as_ref())
        .map_err(|_| LlmError::invalid_request("failed parsing generated Ed25519 PKCS8 keypair"))?;
    let pub_bytes = pair.public_key().as_ref().to_vec();
    Ok((doc.as_ref().to_vec(), pub_bytes))
}

/// Serializes `snapshot` and signs it with the Ed25519 PKCS#8 private key `pkcs8_key`.
///
/// # Errors
///
/// [`LlmError::InvalidRequest`] if `pkcs8_key` is not a valid Ed25519 PKCS#8 key or the
/// snapshot cannot be serialized.
pub fn sign_catalog(
    snapshot: &CatalogSnapshot,
    pkcs8_key: &[u8],
    key_id: impl Into<String>,
) -> Result<SignedCatalogEnvelope, LlmError> {
    let pair = Ed25519KeyPair::from_pkcs8(pkcs8_key)
        .map_err(|_| LlmError::invalid_request("invalid Ed25519 PKCS8 signing key"))?;
    let payload_json = serde_json::to_string_pretty(snapshot).map_err(|err| {
        LlmError::invalid_request(format!("failed serializing catalog snapshot: {err}"))
    })?;
    let sig = pair.sign(payload_json.as_bytes());
    Ok(SignedCatalogEnvelope {
        key_id: key_id.into(),
        payload_json,
        signature_b64: STANDARD.encode(sig.as_ref()),
    })
}

/// Checks the envelope's signature against the 32-byte raw Ed25519 `public_key_bytes` and,
/// only if it is valid, parses the payload.
///
/// # Errors
///
/// [`LlmError::InvalidRequest`] if the signature is not valid base64, does not verify, or the
/// verified payload is not a valid snapshot.
pub fn verify_catalog(
    envelope: &SignedCatalogEnvelope,
    public_key_bytes: &[u8],
) -> Result<CatalogSnapshot, LlmError> {
    let sig = STANDARD
        .decode(envelope.signature_b64.as_bytes())
        .map_err(|err| {
            LlmError::invalid_request(format!(
                "invalid base64 signature on catalog envelope: {err}"
            ))
        })?;
    let peer_key = UnparsedPublicKey::new(&ED25519, public_key_bytes);
    peer_key
        .verify(envelope.payload_json.as_bytes(), &sig)
        .map_err(|_| {
            LlmError::invalid_request(format!(
                "catalog Ed25519 signature verification failed for key `{}`",
                envelope.key_id
            ))
        })?;
    serde_json::from_str(&envelope.payload_json).map_err(|err| {
        LlmError::invalid_request(format!("invalid verified catalog JSON payload: {err}"))
    })
}

/// Like [`verify_catalog`], and also refuses a snapshot older than `current`, so a validly
/// signed but superseded snapshot cannot be replayed to roll prices back.
///
/// The snapshot's `generated_at` must be an RFC 3339 timestamp or a `YYYY-MM-DD` date (read as
/// midnight UTC). A snapshot as old as `current` is accepted, so reloading the same snapshot
/// works. If `current`'s own time cannot be read, any readable time is accepted.
///
/// # Errors
///
/// [`LlmError::InvalidRequest`] for anything [`verify_catalog`] rejects, a `generated_at` that
/// is not a readable time, or one earlier than `current.generated_at()`.
pub fn verify_catalog_update(
    envelope: &SignedCatalogEnvelope,
    public_key_bytes: &[u8],
    current: &Catalog,
) -> Result<CatalogSnapshot, LlmError> {
    let snapshot = verify_catalog(envelope, public_key_bytes)?;
    let incoming = snapshot_time(&snapshot.generated_at).ok_or_else(|| {
        LlmError::invalid_request(format!(
            "catalog snapshot `generated_at` `{}` is not an RFC 3339 time or a date",
            snapshot.generated_at
        ))
    })?;
    if let Some(loaded) = snapshot_time(current.generated_at())
        && incoming < loaded
    {
        return Err(LlmError::invalid_request(format!(
            "catalog snapshot generated at `{}` is older than the loaded catalog (`{}`); \
             refusing to roll back",
            snapshot.generated_at,
            current.generated_at()
        )));
    }
    Ok(snapshot)
}

/// Nanoseconds since the Unix epoch for an RFC 3339 timestamp (`2026-12-13T08:00:00Z`,
/// `2026-12-13T08:00:00.5+01:00`) or a bare date (`2026-12-13`, midnight UTC).
fn snapshot_time(raw: &str) -> Option<i128> {
    let raw = raw.trim();
    let digits = |s: &str| -> Option<i64> {
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse().ok())
            .flatten()
    };
    let (date, rest) = raw.split_at_checked(10)?;
    let mut ymd = date.split('-');
    let (y, m, d) = (
        digits(ymd.next()?)?,
        digits(ymd.next()?)?,
        digits(ymd.next()?)?,
    );
    if ymd.next().is_some()
        || date.as_bytes()[4] != b'-'
        || date.as_bytes()[7] != b'-'
        || !(1..=12).contains(&m)
    {
        return None;
    }
    if d < 1 || d > days_in_month(y, m) {
        return None;
    }
    let mut nanos = i128::from(days_from_civil(y, m, d)) * 86_400 * 1_000_000_000;
    if rest.is_empty() {
        return Some(nanos);
    }
    let rest = rest.strip_prefix(['T', 't', ' '])?;
    let (clock, offset_secs) = if let Some(clock) = rest.strip_suffix(['Z', 'z']) {
        (clock, 0)
    } else {
        let split = rest.len().checked_sub(6)?;
        let (clock, offset) = rest.split_at_checked(split)?;
        let sign = match offset.as_bytes()[0] {
            b'+' => 1,
            b'-' => -1,
            _ => return None,
        };
        let (oh, om) = offset[1..].split_once(':')?;
        let (oh, om) = (digits(oh)?, digits(om)?);
        if oh > 23 || om > 59 {
            return None;
        }
        (clock, sign * (oh * 3_600 + om * 60))
    };
    let (hms, fraction) = clock.split_once('.').unwrap_or((clock, ""));
    let mut parts = hms.split(':');
    let (h, mi, sec) = (
        digits(parts.next()?)?,
        digits(parts.next()?)?,
        digits(parts.next()?)?,
    );
    if parts.next().is_some() || h > 23 || mi > 59 || sec > 60 || fraction.len() > 9 {
        return None;
    }
    let frac_nanos = if fraction.is_empty() {
        0
    } else {
        digits(fraction)? * 10_i64.pow(9 - fraction.len() as u32)
    };
    nanos += i128::from(h * 3_600 + mi * 60 + sec - offset_secs) * 1_000_000_000;
    Some(nanos + i128::from(frac_nanos))
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days from 1970-01-01 to the proleptic Gregorian date `y-m-d` (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Model capabilities, prices and aliases, looked up by model id or alias.
///
/// [`Catalog::default`] is [`Catalog::builtin`].
#[derive(Debug, Clone)]
pub struct Catalog {
    models: BTreeMap<String, CatalogModelEntry>,
    aliases: BTreeMap<String, String>,
    generated_at: String,
}

impl Default for Catalog {
    fn default() -> Self {
        Self::builtin()
    }
}

impl Catalog {
    /// A catalog holding exactly the snapshot's models. If two models claim the same alias,
    /// the one with the later id wins.
    pub fn from_snapshot(snapshot: CatalogSnapshot) -> Self {
        let mut aliases = BTreeMap::new();
        for (id, entry) in &snapshot.models {
            for alias in &entry.aliases {
                aliases.insert(alias.clone(), id.clone());
            }
        }
        Self {
            models: snapshot.models,
            aliases,
            generated_at: snapshot.generated_at,
        }
    }

    /// When the snapshot this catalog was built from was produced, as given in its
    /// [`CatalogSnapshot::generated_at`]. [`merge_snapshot`](Self::merge_snapshot) advances it
    /// to the incoming snapshot's time when that is later.
    pub fn generated_at(&self) -> &str {
        &self.generated_at
    }

    /// A snapshot of every model, stamped with `generated_at`, for example to sign or save.
    pub fn to_snapshot(&self, generated_at: impl Into<String>) -> CatalogSnapshot {
        CatalogSnapshot {
            schema_version: 1,
            generated_at: generated_at.into(),
            models: self.models.clone(),
        }
    }

    /// The catalog compiled into this version: a curated set of current models from OpenAI,
    /// Anthropic, Google Gemini, AWS Bedrock and several OpenAI-compatible providers, with list
    /// prices as of each entry's `checked_at` date.
    pub fn builtin() -> Self {
        use CapabilityLevel::{BestEffort, Native, Unsupported};
        const OPENAI: &str = "https://developers.openai.com/api/docs/pricing";
        const OPENAI_DEPRECATIONS: &str = "https://developers.openai.com/api/docs/deprecations";
        const ANTHROPIC: &str = "https://platform.claude.com/docs/en/about-claude/pricing";
        const GEMINI: &str = "https://aistudio.google.com/docs/pricing";
        // Grounding with Google Search on Gemini 3 and later: $14 per 1,000 search queries
        // after a monthly free allowance the catalog cannot track, so it bills every query.
        const GEMINI_SEARCH_MICROS: u64 = 14_000;
        const GEMINI_CHANGELOG: &str = "https://aistudio.google.com/docs/changelog";
        const DEEPSEEK: &str = "https://api-docs.deepseek.com/quick_start/pricing";
        const BEDROCK: &str =
            "https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy";
        // The broader review predates the latest Grok update.
        const REVIEWED: &str = "2026-12-13";

        // OpenAI regional processing (data residency) hosts add 10% for models released on or
        // after 2026-03-05. The client reports the host's region (`eu.api.openai.com` is `eu`)
        // as the call's inference geography. Storage-only regions are not known to carry it.
        let residency = |pricing: ModelPricing| {
            ["us", "eu", "au", "jp", "in", "ae"]
                .into_iter()
                .fold(pricing, |p, region| {
                    p.with_multiplier(format!("geo:{region}"), 1_100)
                })
        };
        // OpenAI GPT-6 family: 30-minute and 12-hour cache writes, and a long-context tier over
        // 272K input tokens that prices the whole request. Fast mode (formerly Priority) is 2x.
        // Background responses on Standard with a 2-hour or 8-hour completion window are 30%
        // and 40% below Standard (public beta on these five models;
        // https://developers.openai.com/api/docs/guides/background).
        let gpt6 = |base: [u64; 5], long: [u64; 5]| {
            let rates = |[input, output, cached, w30m, w12h]: [u64; 5]| {
                ModelPricing::new(input, output)
                    .with_cache_read(cached)
                    .with_cache_write_30m(w30m)
                    .with_cache_write_12h(w12h)
            };
            residency(rates(base))
                .with_long_context(272_000, rates(long))
                .with_multiplier("tier:priority", 2_000)
                .with_multiplier("tier:fast", 2_000)
                .with_multiplier("window:2h", 700)
                .with_multiplier("window:8h", 600)
        };
        // Anthropic first party: input / output / cache read / 5m write / 1h write. US-only
        // inference (`inference_geo: "us"`) costs 1.1x on Claude 4.6 and later; web search
        // is $10 per 1,000 searches.
        let claude = |[input, output, read, w5m, w1h]: [u64; 5]| {
            ModelPricing::new(input, output)
                .with_cache_read(read)
                .with_cache_write_5m(w5m)
                .with_cache_write_1h(w1h)
                .with_tool_call("web_search", 10_000)
        };
        let claude_46 = |rates: [u64; 5]| claude(rates).with_multiplier("geo:us", 1_100);
        // Bedrock: global cross-region profiles cost the same as Anthropic first party;
        // in-region and geographic profiles (`us.`, `eu.`, `jp.`, `au.`, ...) carry a 10%
        // premium on Claude 4.5 and later. The two are separate entries because Bedrock does not
        // report the routing in its usage.
        let bedrock_claude = |[input, output, read, w5m, w1h]: [u64; 5], regional: bool| {
            let rate = |micros: u64| if regional { micros / 10 * 11 } else { micros };
            ModelPricing::new(rate(input), rate(output))
                .with_cache_read(rate(read))
                .with_cache_write_5m(rate(w5m))
                .with_cache_write_1h(rate(w1h))
        };
        let flash = |input: u64, output: u64, cached: u64| {
            ModelPricing::new(input, output).with_cache_read(cached)
        };
        let grok = |cached: u64| {
            flash(2_000_000, 6_000_000, cached)
                .with_long_context(199_999, flash(4_000_000, 12_000_000, cached * 2))
        };
        let utc = |date: &str| ScheduledPricing::parse_utc(date).expect("catalog dates are valid");
        // Gemini API tiers: Flex is half the Standard rate, Priority 1.8x; web search grounding
        // is billed per query.
        let gemini_tiers = |pricing: ModelPricing| {
            pricing
                .with_multiplier("tier:flex", 500)
                .with_multiplier("tier:priority", 1_800)
                .with_tool_call("web_search", GEMINI_SEARCH_MICROS)
        };
        // From 2027-01-12 every Gemini 4 model charges cache writes (5-minute TTL by default)
        // at 1.25x the tier's input rate; until then caching is implicit and writes are free.
        let gemini_4 = |input: u64, output: u64, cached: u64| {
            gemini_tiers(flash(input, output, cached)).with_scheduled(
                utc("2027-01-12"),
                gemini_tiers(flash(input, output, cached).with_cache_write_5m(input / 4 * 5)),
            )
        };
        // DeepSeek bills half its (peak) list price off-peak: all weekend, and on weekdays
        // outside 01:00-04:00 and 06:00-10:00 UTC. Chinese public holidays are also off-peak,
        // but are not modelled, so a call on one is estimated at the peak rate.
        let deepseek = |input: u64, output: u64, cached: u64| {
            let weekdays = [1, 2, 3, 4, 5];
            flash(input, output, cached)
                .with_time_window(TimeWindow::new([6, 7], 0, 24, 500))
                .with_time_window(TimeWindow::new(weekdays, 0, 1, 500))
                .with_time_window(TimeWindow::new(weekdays, 4, 6, 500))
                .with_time_window(TimeWindow::new(weekdays, 10, 24, 500))
        };
        let openai_caps = |c: &mut ModelCapabilities| {
            c.logprobs = Native;
            c.audio_in = Native;
            c.batch = openai_batch();
        };

        let entries = vec![
            // ---- OpenAI ----
            Builtin::new("gpt-6.3-astra", "openai", chat(1_050_000, 128_000))
                .caps(openai_caps)
                .pricing(gpt6(
                    [8_000_000, 40_000_000, 400_000, 10_000_000, 20_000_000],
                    [16_000_000, 60_000_000, 800_000, 20_000_000, 40_000_000],
                ))
                .checked(REVIEWED, OPENAI),
            Builtin::new("gpt-6.2-astra", "openai", chat(1_050_000, 128_000))
                .caps(openai_caps)
                .pricing(
                    gpt6(
                        [8_000_000, 40_000_000, 400_000, 10_000_000, 20_000_000],
                        [16_000_000, 60_000_000, 800_000, 20_000_000, 40_000_000],
                    )
                    // Ultrafast is 3x until 2027-02-28, then 6x.
                    .with_multiplier("tier:ultrafast", 3_000),
                )
                .checked(REVIEWED, OPENAI),
            Builtin::new("gpt-6.2-sol", "openai", chat(1_050_000, 128_000))
                .caps(openai_caps)
                .aliases(&["gpt-6-flagship", "reasoning-openai"])
                .pricing(
                    gpt6(
                        [2_000_000, 10_000_000, 100_000, 2_500_000, 5_000_000],
                        [4_000_000, 15_000_000, 200_000, 5_000_000, 10_000_000],
                    )
                    .with_multiplier("tier:ultrafast", 3_000),
                )
                .checked(REVIEWED, OPENAI),
            Builtin::new("gpt-6.1-terra", "openai", chat(1_050_000, 128_000))
                .caps(|c| {
                    c.logprobs = Native;
                    c.audio_in = Native;
                })
                .pricing(
                    gpt6(
                        [1_000_000, 5_000_000, 50_000, 1_250_000, 2_500_000],
                        [2_000_000, 7_500_000, 100_000, 2_500_000, 5_000_000],
                    )
                    .with_multiplier("tier:flex", 500),
                )
                .checked(REVIEWED, OPENAI),
            Builtin::new("gpt-6-luna", "openai", chat(1_050_000, 128_000))
                .caps(|c| c.logprobs = Native)
                .pricing(
                    gpt6(
                        [100_000, 500_000, 10_000, 125_000, 250_000],
                        [200_000, 750_000, 20_000, 250_000, 500_000],
                    )
                    .with_multiplier("tier:flex", 500),
                )
                .checked(REVIEWED, OPENAI),
            Builtin::new("gpt-5.4", "openai", chat(1_050_000, 128_000))
                .caps(openai_caps)
                .aliases(&["smart-general"])
                .pricing(
                    residency(ModelPricing::new(2_500_000, 15_000_000))
                        .with_cache_read(250_000)
                        .with_long_context(
                            272_000,
                            ModelPricing::new(5_000_000, 22_500_000).with_cache_read(500_000),
                        )
                        .with_multiplier("tier:flex", 500)
                        .with_multiplier("tier:priority", 2_000)
                        .with_multiplier("tier:fast", 2_000),
                )
                .checked(REVIEWED, OPENAI),
            Builtin::new("gpt-5.4-mini", "openai", chat(400_000, 128_000))
                .caps(|c| {
                    c.logprobs = Native;
                    c.batch = openai_batch();
                })
                .aliases(&["fast-openai"])
                .pricing(
                    residency(ModelPricing::new(750_000, 4_500_000))
                        .with_cache_read(75_000)
                        .with_multiplier("tier:priority", 2_000)
                        .with_multiplier("tier:fast", 2_000),
                )
                .checked(REVIEWED, OPENAI),
            // Shut down on 2026-12-11; OpenAI names gpt-6.2-sol as the replacement.
            Builtin::new("o3", "openai", chat(200_000, 100_000))
                .caps(|c| c.batch = openai_batch())
                .pricing(ModelPricing::new(2_000_000, 8_000_000).with_cache_read(500_000))
                .deprecated()
                .checked(REVIEWED, OPENAI_DEPRECATIONS),
            Builtin::new("text-embedding-3-large", "openai", embeddings(8_191))
                .aliases(&["embed-openai"])
                .pricing(ModelPricing::new(130_000, 0))
                .checked(REVIEWED, OPENAI),
            // ---- Anthropic ----
            Builtin::new("claude-fable-5-2", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.batch = anthropic_batch();
                    c.preserved_thinking = true;
                    c.mid_conversation_system = true;
                })
                .aliases(&["claude-fable"])
                .pricing(
                    claude_46([8_000_000, 40_000_000, 200_000, 10_000_000, 16_000_000])
                        .with_multiplier("speed:fast", 2_000),
                )
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-fable-5-1", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.batch = anthropic_batch();
                    c.preserved_thinking = true;
                    c.mid_conversation_system = true;
                })
                .pricing(claude_46([
                    10_000_000, 50_000_000, 250_000, 12_500_000, 20_000_000,
                ]))
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-opus-5-5", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.batch = anthropic_batch();
                    c.preserved_thinking = true;
                    c.mid_conversation_system = true;
                })
                .pricing(
                    claude_46([4_000_000, 20_000_000, 200_000, 5_000_000, 8_000_000])
                        .with_multiplier("speed:fast", 2_000),
                )
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-opus-5", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.batch = anthropic_batch();
                    c.mid_conversation_system = true;
                })
                .pricing(
                    claude_46([5_000_000, 25_000_000, 500_000, 6_250_000, 10_000_000])
                        .with_multiplier("speed:fast", 2_000),
                )
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-opus-4-8", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.batch = anthropic_batch();
                    c.mid_conversation_system = true;
                })
                .pricing(claude_46([
                    5_000_000, 25_000_000, 500_000, 6_250_000, 10_000_000,
                ]))
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-opus-4-7", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| c.batch = anthropic_batch())
                .aliases(&["agentic-general"])
                .pricing(claude_46([
                    5_000_000, 25_000_000, 500_000, 6_250_000, 10_000_000,
                ]))
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-sonnet-5-5", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.batch = anthropic_batch();
                    c.preserved_thinking = true;
                    c.mid_conversation_system = true;
                })
                .pricing(claude_46([
                    2_000_000, 10_000_000, 100_000, 2_500_000, 4_000_000,
                ]))
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-sonnet-5", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| c.batch = anthropic_batch())
                .pricing(claude_46([
                    2_000_000, 10_000_000, 200_000, 2_500_000, 4_000_000,
                ]))
                .checked(REVIEWED, ANTHROPIC),
            Builtin::new("claude-sonnet-4-6", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| c.batch = anthropic_batch())
                .aliases(&["balanced-general"])
                .pricing(claude_46([
                    3_000_000, 15_000_000, 300_000, 3_750_000, 6_000_000,
                ]))
                .checked(REVIEWED, ANTHROPIC),
            // Prompts over 100K tokens price the whole request at the higher tier.
            Builtin::new("claude-haiku-5-5", "anthropic", chat(1_000_000, 128_000))
                .caps(|c| {
                    c.preserved_thinking = true;
                    c.mid_conversation_system = true;
                })
                .aliases(&["claude-haiku-5"])
                .pricing(
                    claude_46([100_000, 500_000, 10_000, 125_000, 200_000]).with_long_context(
                        100_000,
                        claude([500_000, 2_500_000, 50_000, 625_000, 1_000_000]),
                    ),
                )
                .checked(REVIEWED, ANTHROPIC),
            // Before Claude 4.6: `inference_geo` is rejected, so no geography multiplier.
            Builtin::new(
                "claude-haiku-4-5-20251001",
                "anthropic",
                chat(200_000, 64_000),
            )
            .aliases(&["claude-haiku-4-5", "cost-anthropic"])
            .pricing(claude([
                1_000_000, 5_000_000, 100_000, 1_250_000, 2_000_000,
            ]))
            .checked(REVIEWED, ANTHROPIC),
            // ---- Google Gemini ----
            // `gemini-4-argon` routes to carbon from 2026-12-15.
            Builtin::new("gemini-4-carbon", "gemini", gemini_chat(1_048_576, 65_536))
                .aliases(&["gemini-4-argon", "smart-gemini"])
                .pricing(gemini_4(4_000_000, 20_000_000, 200_000))
                .checked(REVIEWED, GEMINI),
            Builtin::new("gemini-4-neon", "gemini", gemini_chat(1_048_576, 65_536))
                .pricing(gemini_4(3_000_000, 15_000_000, 150_000))
                .checked(REVIEWED, GEMINI),
            Builtin::new(
                "gemini-4-hydrogen",
                "gemini",
                gemini_chat(1_048_576, 65_536),
            )
            .pricing(gemini_4(1_500_000, 7_500_000, 75_000))
            .checked(REVIEWED, GEMINI),
            // Introductory prices through 2026-12-31; Google doubles gemini-3.8-flash and
            // gemini-3.6-flash on 2027-01-01 (taken as midnight UTC: the date is all Google
            // gives).
            Builtin::new("gemini-3.8-flash", "gemini", gemini_chat(1_048_576, 65_536))
                .aliases(&["fast-gemini"])
                .pricing(
                    gemini_tiers(flash(750_000, 3_750_000, 75_000)).with_scheduled(
                        utc("2027-01-01"),
                        gemini_tiers(flash(1_500_000, 7_500_000, 150_000)),
                    ),
                )
                .checked(REVIEWED, GEMINI),
            Builtin::new("gemini-3.6-flash", "gemini", gemini_chat(1_048_576, 65_536))
                .pricing(
                    flash(750_000, 3_750_000, 75_000)
                        .with_tool_call("web_search", GEMINI_SEARCH_MICROS)
                        .with_scheduled(
                            utc("2027-01-01"),
                            flash(1_500_000, 7_500_000, 150_000)
                                .with_tool_call("web_search", GEMINI_SEARCH_MICROS),
                        ),
                )
                .checked(REVIEWED, GEMINI),
            Builtin::new(
                "gemini-3.5-flash-lite",
                "gemini",
                gemini_chat(1_048_576, 65_536),
            )
            .pricing(
                flash(300_000, 2_500_000, 30_000)
                    .with_tool_call("web_search", GEMINI_SEARCH_MICROS),
            )
            .checked(REVIEWED, GEMINI),
            Builtin::new(
                "gemini-3.1-flash-lite",
                "gemini",
                gemini_chat(1_048_576, 65_536),
            )
            .aliases(&["cost-gemini"])
            .pricing(
                flash(250_000, 1_500_000, 25_000)
                    .with_tool_call("web_search", GEMINI_SEARCH_MICROS),
            )
            .checked(REVIEWED, GEMINI),
            Builtin::new("gemini-embedding-2", "gemini", embeddings(8_192))
                .pricing(ModelPricing::new(200_000, 0))
                .checked(REVIEWED, GEMINI),
            // Routed to gemini-3.8-flash since 2026-12-01; its old list price is the higher
            // of the two, so it stays as a conservative bound.
            Builtin::new("gemini-2.5-pro", "gemini", gemini_chat(1_048_576, 65_536))
                .pricing(flash(1_250_000, 10_000_000, 312_500))
                .deprecated()
                .checked(REVIEWED, GEMINI_CHANGELOG),
            // Routed to gemini-3.5-flash-lite since 2026-12-01, so priced at that model's
            // (higher) rates.
            Builtin::new("gemini-2.5-flash", "gemini", gemini_chat(1_048_576, 65_536))
                .pricing(flash(300_000, 2_500_000, 30_000))
                .deprecated()
                .checked(REVIEWED, GEMINI_CHANGELOG),
            // Available only to projects that used it before; not for new work.
            Builtin::new(
                "gemini-2.5-flash-lite",
                "gemini",
                gemini_chat(1_048_576, 65_536),
            )
            .pricing(flash(100_000, 400_000, 10_000))
            .deprecated()
            .checked(REVIEWED, GEMINI),
            // ---- OpenAI-compatible hosted providers ----
            // Prompts of 200K tokens or more price the whole request at the higher tier.
            Builtin::new("grok-4.7", "xai", chat(500_000, 0))
                .aliases(&["xai-flagship", "grok-4.7-latest"])
                .pricing(grok(500_000))
                .checked(
                    CATALOG_REVIEWED,
                    "https://docs.x.ai/developers/models/grok-4.7",
                ),
            Builtin::new("grok-4.6", "xai", chat(500_000, 0))
                .aliases(&["grok-4.6-latest"])
                .pricing(grok(500_000))
                .checked(
                    CATALOG_REVIEWED,
                    "https://docs.x.ai/developers/models/grok-4.6",
                ),
            Builtin::new("grok-4.5", "xai", chat(500_000, 0))
                .aliases(&["grok-4.5-latest", "grok-build-latest"])
                .pricing(grok(300_000))
                .checked(
                    CATALOG_REVIEWED,
                    "https://docs.x.ai/developers/models/grok-4.5",
                ),
            Builtin::new("grok-4.3", "xai", chat(1_000_000, 0))
                .aliases(&["grok-4.3-latest"])
                .pricing(
                    flash(1_250_000, 2_500_000, 200_000)
                        .with_long_context(199_999, flash(2_500_000, 5_000_000, 400_000)),
                )
                .checked(
                    CATALOG_REVIEWED,
                    "https://docs.x.ai/developers/models/grok-4.3",
                ),
            // Retired 2026-05-15; requests now go to grok-4.3.
            Builtin::new("grok-3", "xai", chat(131_072, 32_768))
                .caps(|c| c.logprobs = Native)
                .pricing(flash(3_000_000, 15_000_000, 750_000))
                .deprecated()
                .checked(
                    REVIEWED,
                    "https://docs.grok.com/developers/migration/may-15-retirement",
                ),
            // Peak list prices, halved off-peak; budget holds use the peak price.
            Builtin::new("deepseek-flash", "deepseek", chat(1_000_000, 384_000))
                .caps(|c| c.vision = Unsupported)
                .pricing(deepseek(300_000, 1_200_000, 6_000))
                .checked(REVIEWED, DEEPSEEK),
            Builtin::new("deepseek-v4-pro", "deepseek", chat(1_000_000, 384_000))
                .caps(|c| c.vision = Unsupported)
                .pricing(deepseek(1_320_000, 3_960_000, 44_000))
                .checked(REVIEWED, DEEPSEEK),
            // Retired 2026-07-24 in favour of deepseek-flash and deepseek-v4-pro.
            Builtin::new("deepseek-chat", "deepseek", chat(128_000, 8_192))
                .caps(|c| {
                    c.reasoning = Unsupported;
                    c.vision = Unsupported;
                    c.logprobs = Native;
                })
                .aliases(&["deepseek-v3"])
                .pricing(flash(270_000, 1_100_000, 70_000))
                .deprecated()
                .checked(REVIEWED, "https://api-docs.deepseek.com/news/news260424/"),
            Builtin::new("deepseek-reasoner", "deepseek", chat(128_000, 64_000))
                .caps(|c| c.vision = Unsupported)
                .aliases(&["deepseek-r1"])
                .pricing(flash(550_000, 2_190_000, 140_000))
                .deprecated()
                .checked(REVIEWED, "https://api-docs.deepseek.com/news/news260424/"),
            // Groq no longer publishes a self-serve price for this model (enterprise only);
            // the last published list price is kept so budgets do not fail closed.
            Builtin::new("llama-3.3-70b-versatile", "groq", {
                let mut c = ModelCapabilities::default();
                c.context_window = 131_072;
                c.max_output_tokens = 32_768;
                c.streaming = Native;
                c.tools = Native;
                c.json_schema = BestEffort;
                c
            })
            .aliases(&["fast-groq"])
            .pricing(ModelPricing::new(590_000, 790_000))
            .checked(REVIEWED, "https://console.groq.com/docs/models"),
            Builtin::new("rerank-v3.5", "cohere", rerank(32_768))
                .aliases(&["rerank-default"])
                .pricing(ModelPricing::new(2_000_000, 0))
                .checked("2026-12-01", "https://cohere.com/pricing"),
            // ---- Local ----
            Builtin::new("qwen3:8b", "local", {
                let mut c = ModelCapabilities::default();
                c.context_window = 32_768;
                c.max_output_tokens = 8_192;
                c.streaming = Native;
                c.tools = Native;
                c.json_schema = BestEffort;
                c.reasoning = Native;
                c.prompt_caching = Native;
                // Ollama does not return logprobs.
                c.logprobs = Unsupported;
                c.local = true;
                c
            })
            .aliases(&["local-default"])
            .pricing(ModelPricing::default())
            .zdr()
            .checked(REVIEWED, "local://ollama"),
            // ---- AWS Bedrock ----
            Builtin::new(
                "anthropic.claude-opus-4-7",
                "bedrock",
                chat(1_000_000, 128_000),
            )
            .caps(|c| c.batch = bedrock_batch())
            .aliases(&[
                "us.anthropic.claude-opus-4-7",
                "eu.anthropic.claude-opus-4-7",
                "jp.anthropic.claude-opus-4-7",
                "au.anthropic.claude-opus-4-7",
                "bedrock-opus",
            ])
            .pricing(bedrock_claude(
                [5_000_000, 25_000_000, 500_000, 6_250_000, 10_000_000],
                true,
            ))
            .zdr()
            .checked(REVIEWED, BEDROCK),
            Builtin::new(
                "global.anthropic.claude-opus-4-7",
                "bedrock",
                chat(1_000_000, 128_000),
            )
            .caps(|c| c.batch = bedrock_batch())
            .pricing(bedrock_claude(
                [5_000_000, 25_000_000, 500_000, 6_250_000, 10_000_000],
                false,
            ))
            .zdr()
            .checked(REVIEWED, BEDROCK),
            // Bedrock caps Sonnet 4.6 output at 64K tokens.
            Builtin::new(
                "anthropic.claude-sonnet-4-6",
                "bedrock",
                chat(1_000_000, 64_000),
            )
            .caps(|c| c.batch = bedrock_batch())
            .aliases(&[
                "us.anthropic.claude-sonnet-4-6",
                "eu.anthropic.claude-sonnet-4-6",
                "jp.anthropic.claude-sonnet-4-6",
                "au.anthropic.claude-sonnet-4-6",
                "bedrock-sonnet",
            ])
            .pricing(bedrock_claude(
                [3_000_000, 15_000_000, 300_000, 3_750_000, 6_000_000],
                true,
            ))
            .zdr()
            .checked(REVIEWED, BEDROCK),
            Builtin::new(
                "global.anthropic.claude-sonnet-4-6",
                "bedrock",
                chat(1_000_000, 64_000),
            )
            .caps(|c| c.batch = bedrock_batch())
            .pricing(bedrock_claude(
                [3_000_000, 15_000_000, 300_000, 3_750_000, 6_000_000],
                false,
            ))
            .zdr()
            .checked(REVIEWED, BEDROCK),
            Builtin::new(
                "anthropic.claude-haiku-4-5-20251001-v1:0",
                "bedrock",
                chat(200_000, 64_000),
            )
            .aliases(&[
                "us.anthropic.claude-haiku-4-5-20251001-v1:0",
                "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
                "jp.anthropic.claude-haiku-4-5-20251001-v1:0",
                "au.anthropic.claude-haiku-4-5-20251001-v1:0",
                "in.anthropic.claude-haiku-4-5-20251001-v1:0",
                "bedrock-haiku",
            ])
            .pricing(bedrock_claude(
                [1_000_000, 5_000_000, 100_000, 1_250_000, 2_000_000],
                true,
            ))
            .zdr()
            .checked(REVIEWED, BEDROCK),
            Builtin::new(
                "global.anthropic.claude-haiku-4-5-20251001-v1:0",
                "bedrock",
                chat(200_000, 64_000),
            )
            .pricing(bedrock_claude(
                [1_000_000, 5_000_000, 100_000, 1_250_000, 2_000_000],
                false,
            ))
            .zdr()
            .checked(REVIEWED, BEDROCK),
            Builtin::new("us.amazon.nova-pro-v1:0", "bedrock", chat(300_000, 5_120))
                .aliases(&["amazon.nova-pro-v1:0", "nova-pro"])
                .pricing(flash(800_000, 3_200_000, 200_000))
                .zdr()
                .checked("2026-12-05", "https://aws.amazon.com/bedrock/pricing/"),
            Builtin::new("us.amazon.nova-lite-v1:0", "bedrock", chat(300_000, 5_120))
                .aliases(&["amazon.nova-lite-v1:0", "nova-lite"])
                .pricing(flash(60_000, 240_000, 15_000))
                .zdr()
                .checked("2026-12-05", "https://aws.amazon.com/bedrock/pricing/"),
            Builtin::new("amazon.titan-embed-text-v2:0", "bedrock", embeddings(8_192))
                .aliases(&["bedrock-embed"])
                .pricing(ModelPricing::new(20_000, 0))
                .zdr()
                .checked("2026-12-05", "https://aws.amazon.com/bedrock/pricing/"),
            Builtin::new("amazon.rerank-v1:0", "bedrock", rerank(32_768))
                .aliases(&["bedrock-rerank"])
                .pricing(ModelPricing::new(1_000_000, 0))
                .zdr()
                .checked("2026-12-05", "https://aws.amazon.com/bedrock/pricing/"),
        ];

        Self::from_snapshot(CatalogSnapshot {
            schema_version: 1,
            generated_at: format!("{CATALOG_REVIEWED}T00:00:00Z"),
            models: entries.into_iter().map(|e| (e.id.clone(), e)).collect(),
        })
    }

    /// The entry whose id is `id_or_alias`, or else the entry that alias points to.
    pub fn resolve(&self, id_or_alias: &str) -> Option<&CatalogModelEntry> {
        if let Some(entry) = self.models.get(id_or_alias) {
            return Some(entry);
        }
        let target = self.aliases.get(id_or_alias)?;
        self.models.get(target)
    }

    /// Rate applicable to a billable deployment. Local discovery placeholders
    /// describe the deployment that supplied them, not the cost of hosting a model
    /// elsewhere. Explicit nonlocal zero rates remain valid.
    pub fn billable_price(&self, model: &str) -> Option<&ModelPricing> {
        let entry = self.resolve(model)?;
        let rate = entry.pricing.as_ref()?;
        (!(entry.capabilities.local && rate == &ModelPricing::default())).then_some(rate)
    }

    /// Every entry, in id order.
    pub fn all_models(&self) -> Vec<&CatalogModelEntry> {
        self.models.values().collect()
    }

    /// The id under which a local listing of `id` from `namespace` is stored: `id` itself,
    /// unless that already names a hosted model or is an alias of any model, in which case
    /// `<namespace>/<id>`. A local runtime can thus never take over a hosted model's price or
    /// capabilities: `resolve("deepseek-r1")` keeps returning the hosted entry even when Ollama
    /// lists a model of that name.
    fn local_id(&self, namespace: &str, id: &str) -> String {
        let taken = self.aliases.contains_key(id)
            || self
                .models
                .get(id)
                .is_some_and(|existing| !existing.capabilities.local);
        if taken {
            format!("{namespace}/{id}")
        } else {
            id.to_string()
        }
    }

    /// Adds models that a local runtime at `endpoint` reports, as free, local, ZDR entries with
    /// best-effort tools and structured output. A local model already in the catalog keeps its
    /// entry; only its context window is updated to the instance's active one. A model whose
    /// name is already a hosted model's id or any model's alias is added as
    /// `<endpoint>/<name>` instead, so it cannot replace that model's entry.
    pub fn overlay_live_models(&mut self, endpoint: &str, instances: &[LocalModelInstance]) {
        for inst in instances {
            let id = self.local_id(endpoint, &inst.id);
            if let Some(existing) = self.models.get_mut(&id) {
                if let Some(ctx) = inst.active_context_window
                    && ctx > 0
                {
                    existing.capabilities.context_window = ctx;
                }
                continue;
            }
            self.models.insert(
                id.clone(),
                CatalogModelEntry {
                    id,
                    aliases: Vec::new(),
                    provider_family: endpoint.to_string(),
                    capabilities: {
                        let mut caps = ModelCapabilities::default();
                        caps.context_window = inst.active_context_window.unwrap_or(8_192);
                        caps.max_output_tokens = 4_096;
                        caps.streaming = CapabilityLevel::Native;
                        caps.tools = CapabilityLevel::BestEffort;
                        caps.json_schema = CapabilityLevel::BestEffort;
                        caps.zdr = true;
                        caps.local = true;
                        caps
                    },
                    pricing: Some(ModelPricing::default()),
                    zdr: true,
                    deprecated: false,
                    checked_at: "live".into(),
                    source_url: format!("local://{endpoint}"),
                },
            );
        }
    }

    /// Adds models found in the local Hugging Face cache, as free, local, ZDR entries in the
    /// `huggingface_cache` family. A local model already in the catalog keeps its entry; its
    /// context window is filled from the cached config only when it is unknown or the
    /// 8,192-token placeholder that [`overlay_live_models`](Self::overlay_live_models) assumes.
    /// A repo id that is already a hosted model's id or any model's alias is added as
    /// `huggingface_cache/<repo id>` instead.
    #[cfg(feature = "hf-cache")]
    pub fn overlay_hf_models(&mut self, models: &[crate::hf_cache::HfCachedModel]) {
        for m in models {
            let ctx = m.context_window();
            let id = self.local_id("huggingface_cache", &m.repo_id);
            if let Some(existing) = self.models.get_mut(&id) {
                let is_default_live =
                    existing.checked_at == "live" && existing.capabilities.context_window == 8_192;
                if (existing.capabilities.context_window == 0 || is_default_live)
                    && let Some(c) = ctx.filter(|&c| c > 0)
                {
                    existing.capabilities.context_window = c;
                }
                continue;
            }
            self.models.insert(
                id.clone(),
                CatalogModelEntry {
                    id,
                    aliases: Vec::new(),
                    provider_family: "huggingface_cache".into(),
                    capabilities: {
                        let mut caps = ModelCapabilities::default();
                        caps.context_window = ctx.unwrap_or(8_192);
                        caps.max_output_tokens = 4_096;
                        caps.streaming = CapabilityLevel::Native;
                        caps.tools = CapabilityLevel::BestEffort;
                        caps.json_schema = CapabilityLevel::BestEffort;
                        caps.zdr = true;
                        caps.local = true;
                        caps
                    },
                    pricing: Some(ModelPricing::default()),
                    zdr: true,
                    deprecated: false,
                    checked_at: "hf_cache".into(),
                    source_url: format!("hf-cache://{}", m.repo_id),
                },
            );
        }
    }

    /// Adds every model in `incoming`, replacing entries with the same id, and rebuilds the
    /// alias index.
    pub fn merge_snapshot(&mut self, incoming: CatalogSnapshot) {
        let later = match (
            snapshot_time(&incoming.generated_at),
            snapshot_time(&self.generated_at),
        ) {
            (Some(new), Some(old)) => new > old,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if later {
            self.generated_at = incoming.generated_at;
        }
        for (id, entry) in incoming.models {
            self.models.insert(id, entry);
        }
        let mut aliases = BTreeMap::new();
        for (id, entry) in &self.models {
            for alias in &entry.aliases {
                aliases.insert(alias.clone(), id.clone());
            }
        }
        self.aliases = aliases;
    }

    /// The cost in microdollars of one million input tokens plus one million output tokens,
    /// which the `Cheapest` strategy ranks by. `Some(0)` for local models and `None` when the
    /// model is unknown or unpriced.
    pub fn estimate_1m_blended_cost(&self, id_or_alias: &str) -> Option<u64> {
        let entry = self.resolve(id_or_alias)?;
        if entry.capabilities.local {
            return Some(0);
        }
        let pricing = entry.pricing.as_ref()?;
        Some(
            pricing
                .input_micros_per_1m
                .saturating_add(pricing.output_micros_per_1m),
        )
    }
}

/// A built-in catalog entry under construction.
struct Builtin(CatalogModelEntry);

impl Builtin {
    fn new(id: &str, provider_family: &str, capabilities: ModelCapabilities) -> Self {
        Self(CatalogModelEntry {
            id: id.into(),
            provider_family: provider_family.into(),
            capabilities,
            ..CatalogModelEntry::default()
        })
    }

    fn caps(mut self, edit: impl FnOnce(&mut ModelCapabilities)) -> Self {
        edit(&mut self.0.capabilities);
        self
    }

    fn aliases(mut self, aliases: &[&str]) -> Self {
        self.0.aliases = aliases.iter().map(|a| (*a).into()).collect();
        self
    }

    fn pricing(mut self, pricing: ModelPricing) -> Self {
        self.0.pricing = Some(pricing);
        self
    }

    /// The provider offers zero data retention for the model.
    fn deprecated(mut self) -> Self {
        self.0.deprecated = true;
        self
    }

    fn zdr(mut self) -> Self {
        self.0.zdr = true;
        self.0.capabilities.zdr = true;
        self
    }

    fn checked(mut self, checked_at: &str, source_url: &str) -> CatalogModelEntry {
        self.0.checked_at = checked_at.into();
        self.0.source_url = source_url.into();
        self.0
    }
}

/// A hosted chat model with streaming, tools, JSON Schema, reasoning, prompt caching and
/// vision.
fn chat(context_window: u64, max_output_tokens: u64) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    caps.context_window = context_window;
    caps.max_output_tokens = max_output_tokens;
    caps.streaming = CapabilityLevel::Native;
    caps.tools = CapabilityLevel::Native;
    caps.json_schema = CapabilityLevel::Native;
    caps.reasoning = CapabilityLevel::Native;
    caps.prompt_caching = CapabilityLevel::Native;
    caps.vision = CapabilityLevel::Native;
    caps
}

/// [`chat`] plus logprobs and audio input, as every Gemini chat model has.
fn gemini_chat(context_window: u64, max_output_tokens: u64) -> ModelCapabilities {
    let mut caps = chat(context_window, max_output_tokens);
    caps.logprobs = CapabilityLevel::Native;
    caps.audio_in = CapabilityLevel::Native;
    caps
}

fn embeddings(context_window: u64) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    caps.context_window = context_window;
    caps.embeddings = CapabilityLevel::Native;
    caps
}

fn rerank(context_window: u64) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    caps.context_window = context_window;
    caps.rerank = CapabilityLevel::Native;
    caps
}

/// OpenAI Batch API limits: 50,000 requests and 200 MB per file.
fn openai_batch() -> BatchCapabilities {
    let mut batch = BatchCapabilities::default();
    batch.supported = true;
    batch.supports_inline = true;
    batch.supports_file_upload = true;
    batch.min_items = Some(1);
    batch.max_items = Some(50_000);
    batch.max_bytes = Some(200 * 1024 * 1024);
    batch
}

/// Anthropic Message Batches limits: 100,000 requests and 256 MB, with cache discounts
/// stacking on the batch discount.
fn anthropic_batch() -> BatchCapabilities {
    let mut batch = BatchCapabilities::default();
    batch.supported = true;
    batch.supports_inline = true;
    batch.supports_file_upload = true;
    batch.min_items = Some(1);
    batch.max_items = Some(100_000);
    batch.max_bytes = Some(256 * 1024 * 1024);
    batch.cache_stacking = true;
    batch
}

/// Bedrock batch inference: S3 input and output only, at least 100 records, ZDR-compatible.
fn bedrock_batch() -> BatchCapabilities {
    let mut batch = BatchCapabilities::default();
    batch.supported = true;
    batch.supports_external_uri = true;
    batch.min_items = Some(100);
    batch.zdr_compatible = true;
    batch
}

/// Parses a `models.dev` `api.json` dump into a [`CatalogSnapshot`], stamping every entry
/// with `checked_at`. The input is not signed or verified; sign the result with
/// [`sign_catalog`] if it will be distributed.
///
/// Provider-qualified listings retain separate rates. A shared unqualified id is left
/// unpriced if providers disagree, including when one provider omits a rate. Missing
/// limits default to a 128,000-token context window and 8,192 output tokens. Entries are not
/// marked ZDR.
///
/// # Errors
///
/// [`LlmError::InvalidRequest`] if `bytes` is not JSON or its root is not an object.
pub fn parse_models_dev_catalog(
    bytes: &[u8],
    checked_at: &str,
) -> Result<CatalogSnapshot, LlmError> {
    let root: serde_json::Value = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::invalid_request(format!("invalid models.dev catalog JSON: {err}"))
    })?;
    let providers = root.as_object().ok_or_else(|| {
        LlmError::invalid_request("models.dev catalog root must be a JSON object keyed by provider")
    })?;

    // A negative or non-finite price is as unknown as a missing one.
    let usd_to_micros = |v: f64| -> Option<u64> {
        if !v.is_finite() || v < 0.0 {
            None
        } else {
            Some((v * 1_000_000.0).round() as u64)
        }
    };

    let mut models = BTreeMap::new();
    for (provider_id, provider_val) in providers {
        let Some(provider_models) = provider_val.get("models").and_then(|v| v.as_object()) else {
            continue;
        };
        for (model_key, model_val) in provider_models {
            let model_id = model_val
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or(model_key.as_str())
                .to_string();

            let context_window = model_val
                .get("limit")
                .and_then(|l| l.get("context"))
                .and_then(|v| v.as_u64())
                .unwrap_or(128_000);
            let max_output_tokens = model_val
                .get("limit")
                .and_then(|l| l.get("output"))
                .and_then(|v| v.as_u64())
                .unwrap_or(8_192);

            let tool_call = model_val
                .get("tool_call")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let reasoning = model_val
                .get("reasoning")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let inputs = model_val
                .get("modalities")
                .and_then(|m| m.get("input"))
                .and_then(|v| v.as_array());
            let has_vision = inputs
                .map(|arr| arr.iter().any(|x| x.as_str() == Some("image")))
                .unwrap_or(false);
            let has_audio = inputs
                .map(|arr| arr.iter().any(|x| x.as_str() == Some("audio")))
                .unwrap_or(false);

            let cost = model_val.get("cost");
            let price = |field: &str| {
                cost.and_then(|c| c.get(field))
                    .and_then(|v| v.as_f64())
                    .and_then(usd_to_micros)
            };
            let cache_read_micros = price("cache_read");
            let cache_write_micros = price("cache_write");
            // Both input and output prices are needed to price a call; anything less is unknown.
            let pricing = match (price("input"), price("output")) {
                (Some(input_micros), Some(output_micros)) => Some({
                    let mut pricing = ModelPricing::default();
                    pricing.input_micros_per_1m = input_micros;
                    pricing.output_micros_per_1m = output_micros;
                    pricing.cache_read_micros_per_1m = cache_read_micros;
                    pricing.cache_write_5m_micros_per_1m = cache_write_micros;
                    pricing
                }),
                _ => None,
            };

            let entry = CatalogModelEntry {
                id: model_id.clone(),
                aliases: vec![format!("{provider_id}/{model_id}")],
                provider_family: provider_id.clone(),
                capabilities: {
                    let mut caps = ModelCapabilities::default();
                    caps.context_window = context_window;
                    caps.max_output_tokens = max_output_tokens;
                    caps.streaming = CapabilityLevel::Native;
                    caps.tools = if tool_call {
                        CapabilityLevel::Native
                    } else {
                        CapabilityLevel::Unsupported
                    };
                    caps.json_schema = CapabilityLevel::BestEffort;
                    caps.reasoning = if reasoning {
                        CapabilityLevel::Native
                    } else {
                        CapabilityLevel::Unsupported
                    };
                    caps.prompt_caching = if cache_read_micros.is_some() {
                        CapabilityLevel::Native
                    } else {
                        CapabilityLevel::Unsupported
                    };
                    caps.vision = if has_vision {
                        CapabilityLevel::Native
                    } else {
                        CapabilityLevel::Unsupported
                    };
                    caps.audio_in = if has_audio {
                        CapabilityLevel::Native
                    } else {
                        CapabilityLevel::Unsupported
                    };
                    caps
                },
                pricing,
                zdr: false,
                deprecated: model_val
                    .get("status")
                    .and_then(|v| v.as_str())
                    .map(|s| s == "deprecated")
                    .unwrap_or(false),
                checked_at: checked_at.to_string(),
                source_url: "https://models.dev/api.json".to_string(),
            };
            // Materialize qualified listings on collision so provider rates stay independent.
            if let Some(existing) = models.get(&model_id) {
                let existing: &CatalogModelEntry = existing;
                let mut first = existing.clone();
                if let Some(alias) = first.aliases.first().cloned() {
                    first.id = alias.clone();
                    first.aliases.clear();
                    models.insert(alias, first);
                }
                let mut qualified = entry.clone();
                qualified.id = format!("{provider_id}/{model_id}");
                qualified.aliases.clear();
                models.insert(qualified.id.clone(), qualified);
                if let Some(base) = models.get_mut(&model_id) {
                    base.aliases.clear();
                    if base.pricing != entry.pricing {
                        base.pricing = None;
                    }
                }
            } else {
                models.insert(model_id, entry);
            }
        }
    }

    Ok(CatalogSnapshot {
        schema_version: 1,
        generated_at: checked_at.to_string(),
        models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instance(id: &str) -> LocalModelInstance {
        let mut instance = LocalModelInstance::default();
        instance.id = id.into();
        instance.active_context_window = Some(16_384);
        instance
    }

    #[test]
    fn a_local_listing_cannot_take_over_a_hosted_alias_or_id() {
        let mut catalog = Catalog::builtin();
        let hosted = catalog.resolve("deepseek-r1").unwrap().clone();
        let gpt = catalog.resolve("gpt-5.4").unwrap().clone();
        for _ in 0..2 {
            catalog.overlay_live_models(
                "ollama",
                &[
                    instance("deepseek-r1"),
                    instance("gpt-5.4"),
                    instance("my-local"),
                ],
            );
        }
        // The hosted entries, prices and limits are untouched.
        assert_eq!(catalog.resolve("deepseek-r1"), Some(&hosted));
        assert_eq!(catalog.resolve("gpt-5.4"), Some(&gpt));
        assert_eq!(
            catalog.billable_price("deepseek-r1"),
            hosted.pricing.as_ref()
        );
        assert!(hosted.pricing.as_ref().unwrap().input_micros_per_1m > 0);
        // The local listings are namespaced, free and local, and overlaying again is stable.
        for id in ["ollama/deepseek-r1", "ollama/gpt-5.4"] {
            let local = catalog.resolve(id).unwrap();
            assert!(local.capabilities.local, "{id}");
            assert_eq!(local.capabilities.context_window, 16_384);
            assert_eq!(catalog.billable_price(id), None);
        }
        assert!(catalog.resolve("ollama/ollama/deepseek-r1").is_none());
        assert!(catalog.resolve("my-local").unwrap().capabilities.local);
        // A local built-in entry is still updated in place.
        catalog.overlay_live_models("ollama", &[instance("qwen3:8b")]);
        let qwen = catalog.resolve("qwen3:8b").unwrap();
        assert_eq!(qwen.capabilities.context_window, 16_384);
        assert!(catalog.resolve("ollama/qwen3:8b").is_none());
    }

    #[test]
    fn built_in_ids_and_aliases_are_unique_and_resolve_to_their_entry() {
        let catalog = Catalog::builtin();
        let mut claimed = BTreeMap::new();
        for entry in catalog.all_models() {
            assert_eq!(catalog.resolve(&entry.id).unwrap().id, entry.id);
            for alias in &entry.aliases {
                assert!(
                    !catalog.models.contains_key(alias),
                    "alias `{alias}` of `{}` is another model's id",
                    entry.id
                );
                if let Some(other) = claimed.insert(alias.clone(), entry.id.clone()) {
                    panic!("alias `{alias}` claimed by `{other}` and `{}`", entry.id);
                }
                assert_eq!(catalog.resolve(alias).unwrap().id, entry.id);
            }
        }
    }

    #[test]
    fn role_aliases_point_at_current_models() {
        let catalog = Catalog::builtin();
        for alias in [
            "smart-general",
            "fast-openai",
            "reasoning-openai",
            "gpt-6-flagship",
            "agentic-general",
            "balanced-general",
            "cost-anthropic",
            "smart-gemini",
            "fast-gemini",
            "cost-gemini",
            "xai-flagship",
            "fast-groq",
            "local-default",
            "bedrock-opus",
            "bedrock-sonnet",
            "bedrock-haiku",
        ] {
            let entry = catalog.resolve(alias).unwrap();
            assert!(!entry.deprecated, "`{alias}` points at `{}`", entry.id);
        }
        assert_eq!(
            catalog.resolve("reasoning-openai").unwrap().id,
            "gpt-6.2-sol"
        );
        // Distinct models, not aliases of their successors.
        assert_eq!(
            catalog.resolve("claude-opus-5").unwrap().id,
            "claude-opus-5"
        );
        assert_eq!(
            catalog.resolve("claude-sonnet-5").unwrap().id,
            "claude-sonnet-5"
        );
        assert_eq!(
            catalog.resolve("gemini-4-argon").unwrap().id,
            "gemini-4-carbon"
        );
    }

    /// Fails when a current built-in entry has not been checked within 120 days of
    /// [`CATALOG_REVIEWED`]: review the entries against their sources, then bump both.
    #[test]
    fn current_built_in_entries_were_checked_recently() {
        let catalog = Catalog::builtin();
        let day = 86_400 * 1_000_000_000_i128;
        let reviewed = snapshot_time(CATALOG_REVIEWED).unwrap();
        assert_eq!(snapshot_time(catalog.generated_at()), Some(reviewed));
        for entry in catalog.all_models() {
            if entry.deprecated || entry.capabilities.local {
                continue;
            }
            let checked = snapshot_time(&entry.checked_at)
                .unwrap_or_else(|| panic!("`{}` checked_at is not a date", entry.id));
            assert!(checked <= reviewed, "`{}` checked after review", entry.id);
            assert!(
                reviewed - checked <= 120 * day,
                "`{}` was last checked on {}; review it against {}",
                entry.id,
                entry.checked_at,
                entry.source_url
            );
        }
    }

    #[test]
    fn audited_prices_and_limits() {
        let catalog = Catalog::builtin();
        let price = |id: &str| catalog.billable_price(id).unwrap().clone();
        let usage = |input: u64, output: u64| {
            let mut usage = connectllm_core::Usage::default();
            usage.input_tokens = input;
            usage.output_tokens = output;
            usage
        };
        // $1 = 1_000_000; one million tokens in and out.
        let cost = |id: &str, input: u64, output: u64| {
            usage(input, output).estimate_cost_microdollars(&price(id))
        };
        assert_eq!(cost("gemini-4-carbon", 1_000_000, 0), 4_000_000);
        assert_eq!(cost("gpt-6.2-sol", 100_000, 100_000), 200_000 + 1_000_000);
        // Over 272K input tokens the whole GPT-6 request moves to the long-context tier.
        assert_eq!(cost("gpt-6.2-sol", 300_000, 0), 1_200_000);
        assert_eq!(cost("claude-haiku-5-5", 100_000, 0), 10_000);
        assert_eq!(cost("claude-haiku-5-5", 100_001, 0), 50_001);
        let luna = catalog.resolve("gpt-6-luna").unwrap();
        assert_eq!(luna.capabilities.context_window, 1_050_000);
        assert_eq!(luna.capabilities.max_output_tokens, 128_000);
        assert_eq!(
            catalog
                .resolve("claude-sonnet-4-6")
                .unwrap()
                .capabilities
                .max_output_tokens,
            128_000
        );
        // Regional Bedrock profiles cost 10% more than global ones.
        assert_eq!(
            price("us.anthropic.claude-opus-4-7").input_micros_per_1m,
            5_500_000
        );
        assert_eq!(
            price("global.anthropic.claude-opus-4-7").input_micros_per_1m,
            5_000_000
        );
        // Anthropic fast mode, US inference and web search.
        let mut fast = usage(1_000_000, 0);
        fast.speed = Some("fast".into());
        fast.inference_geo = Some("us".into());
        fast.server_tool_calls.insert("web_search".into(), 2);
        assert_eq!(
            fast.estimate_cost_microdollars(&price("claude-opus-5-5")),
            8_800_000 + 20_000
        );
        let ollama = catalog.resolve("qwen3:8b").unwrap();
        assert_eq!(ollama.capabilities.logprobs, CapabilityLevel::Unsupported);
    }

    #[test]
    fn openai_regional_processing_costs_ten_percent_more() {
        let catalog = Catalog::builtin();
        let mut usage = connectllm_core::Usage::default();
        // Under the 272K long-context threshold.
        usage.input_tokens = 100_000;
        for (id, plain) in [
            ("gpt-6.3-astra", 800_000),
            ("gpt-6-luna", 10_000),
            ("gpt-5.4", 250_000),
            ("gpt-5.4-mini", 75_000),
        ] {
            let pricing = catalog.billable_price(id).unwrap();
            usage.inference_geo = None;
            assert_eq!(usage.estimate_cost_microdollars(pricing), plain, "{id}");
            for region in ["us", "eu", "au", "jp", "in", "ae"] {
                usage.inference_geo = Some(region.into());
                assert_eq!(
                    usage.estimate_cost_microdollars(pricing),
                    plain / 10 * 11,
                    "{id} {region}"
                );
            }
            usage.inference_geo = Some("gb".into());
            assert_eq!(usage.estimate_cost_microdollars(pricing), plain, "{id} gb");
        }
        // Models released before 2026-03-05 carry no uplift.
        usage.inference_geo = Some("eu".into());
        for id in ["o3", "text-embedding-3-large"] {
            let pricing = catalog.billable_price(id).unwrap();
            usage.inference_geo = None;
            let plain = usage.estimate_cost_microdollars(pricing);
            usage.inference_geo = Some("eu".into());
            assert_eq!(usage.estimate_cost_microdollars(pricing), plain, "{id}");
        }
    }

    #[test]
    fn announced_price_changes_and_off_peak_rates() {
        use connectllm_core::{BillingMode, Usage};
        let catalog = Catalog::builtin();
        let price = |id: &str| catalog.billable_price(id).unwrap().clone();
        let at = |date: &str| ScheduledPricing::parse_utc(date).unwrap();
        let mut usage = Usage::default();
        usage.input_tokens = 1_000_000;
        usage.output_tokens = 1_000_000;

        // gemini-3.8-flash and gemini-3.6-flash double on 2027-01-01, Flex included.
        for id in ["gemini-3.8-flash", "gemini-3.6-flash"] {
            let flash = price(id);
            assert_eq!(
                usage.estimate_cost_microdollars_at(&flash, at("2026-12-31T23:59:59Z")),
                4_500_000,
                "{id}"
            );
            assert_eq!(
                usage.estimate_cost_microdollars_at(&flash, at("2027-01-01")),
                9_000_000,
                "{id}"
            );
        }
        let mut flex = usage.clone();
        flex.service_tier = Some("flex".into());
        assert_eq!(
            flex.estimate_cost_microdollars_at(&price("gemini-3.8-flash"), at("2027-01-01")),
            4_500_000
        );

        // Gemini 4 cache writes cost 1.25x the input rate from 2027-01-12.
        let mut writes = Usage::default();
        writes.input_tokens = 1_000_000;
        writes.cache_write_tokens = Some(1_000_000);
        for (id, before, after) in [
            ("gemini-4-carbon", 4_000_000, 5_000_000),
            ("gemini-4-neon", 3_000_000, 3_750_000),
            ("gemini-4-hydrogen", 1_500_000, 1_875_000),
        ] {
            let pricing = price(id);
            assert_eq!(
                writes.estimate_cost_microdollars_at(&pricing, at("2027-01-11T23:59:59Z")),
                before,
                "{id}"
            );
            assert_eq!(
                writes.estimate_cost_microdollars_at(&pricing, at("2027-01-12")),
                after,
                "{id}"
            );
            // A hold made before the change already covers the write rate.
            let bound = pricing.upper_bound_at(1_000, BillingMode::default(), at("2026-12-13"));
            assert_eq!(bound.input_micros_per_1m, after, "{id}");
        }

        // DeepSeek: half price off-peak (weekends, and weekdays outside 01-04 and 06-10 UTC).
        let flash = price("deepseek-flash");
        // 2026-12-14 is a Monday.
        for (time, cost) in [
            ("2026-12-14T00:59:59Z", 750_000),
            ("2026-12-14T01:00:00Z", 1_500_000),
            ("2026-12-14T03:59:59Z", 1_500_000),
            ("2026-12-14T04:00:00Z", 750_000),
            ("2026-12-14T06:00:00Z", 1_500_000),
            ("2026-12-14T10:00:00Z", 750_000),
            ("2026-12-19T02:00:00Z", 750_000),
            ("2026-12-20T07:00:00Z", 750_000),
        ] {
            assert_eq!(
                usage.estimate_cost_microdollars_at(&flash, at(time)),
                cost,
                "{time}"
            );
        }
        let bound = flash.upper_bound_at(1_000, BillingMode::default(), at("2026-12-19"));
        assert_eq!(bound.output_micros_per_1m, 1_200_000);
    }

    fn signed(generated_at: &str) -> (SignedCatalogEnvelope, Vec<u8>) {
        let (pkcs8, public) = generate_ed25519_keypair_pkcs8().unwrap();
        let snapshot = Catalog::builtin().to_snapshot(generated_at);
        (sign_catalog(&snapshot, &pkcs8, "k1").unwrap(), public)
    }

    #[test]
    fn an_older_signed_snapshot_cannot_replace_a_newer_one() {
        let current = Catalog::builtin();
        let (old, old_key) = signed("2026-12-01T00:00:00Z");
        // The signature is valid, so plain verification accepts it ...
        assert!(verify_catalog(&old, &old_key).is_ok());
        // ... but it is older than the loaded catalog.
        let err = verify_catalog_update(&old, &old_key, &current).unwrap_err();
        assert!(err.to_string().contains("older"), "{err}");

        for fresh in [
            current.generated_at(),
            CATALOG_REVIEWED,
            &format!("{CATALOG_REVIEWED}T09:30:00.25+02:00"),
        ] {
            let (envelope, key) = signed(fresh);
            let snapshot = verify_catalog_update(&envelope, &key, &current).unwrap();
            let mut loaded = Catalog::from_snapshot(snapshot);
            assert_eq!(loaded.generated_at(), fresh);
            // Once loaded, the old snapshot is refused against it too.
            let err = verify_catalog_update(&old, &old_key, &loaded).unwrap_err();
            assert!(err.to_string().contains("older"), "{err}");
            loaded.merge_snapshot(Catalog::builtin().to_snapshot("2026-12-02"));
            assert_eq!(loaded.generated_at(), fresh);
        }

        let (unreadable, key) = signed("yesterday");
        assert!(verify_catalog_update(&unreadable, &key, &current).is_err());
    }

    #[test]
    fn snapshot_times_parse_rfc3339_and_dates() {
        let secs = |raw: &str| snapshot_time(raw).map(|n| n / 1_000_000_000);
        assert_eq!(secs("1970-01-01"), Some(0));
        assert_eq!(secs("1970-01-01T00:00:01Z"), Some(1));
        assert_eq!(secs("2026-12-13T00:00:00Z"), Some(1_797_120_000));
        assert_eq!(
            secs("2026-12-13T01:00:00+01:00"),
            secs("2026-12-13T00:00:00Z")
        );
        assert_eq!(secs("2024-02-29"), Some(1_709_164_800));
        assert!(snapshot_time("2026-12-13T00:00:00.5Z") > snapshot_time("2026-12-13T00:00:00Z"));
        for bad in [
            "",
            "2026-13-01",
            "2025-02-29",
            "2026-1-013",
            "2026-12-13T25:00:00Z",
            "2026-12-13T00:00:00",
            "2026-12-13T00:00:00+0100",
            "2026-12-13T00:00:00.1234567891Z",
        ] {
            assert_eq!(snapshot_time(bad), None, "{bad}");
        }
    }
}
