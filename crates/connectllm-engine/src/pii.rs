//! Pattern-based detection of personal data and secrets in requests, and the policy that
//! acts on it.
//!
//! [`PiiScanner`] finds API keys, private keys, email addresses, US SSNs and payment card
//! numbers. [`PiiPolicy`] decides what the client does with a hit: nothing, pin the request to
//! local or zero-data-retention endpoints, or refuse it. Scanning is a routing guard, not a
//! data-loss-prevention system; see [`PiiScanner`] for what it misses.

use connectllm_core::{
    ChatRequest, ContentBlock, McpServerConfig, MediaSource, Message, ToolDefinition,
    ToolResultContent,
};
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use std::sync::LazyLock;

/// A kind of sensitive value that [`PiiScanner`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PiiKind {
    /// A US Social Security number.
    Ssn,
    /// A payment card number that passes the Luhn check.
    CreditCard,
    /// An email address.
    Email,
    /// An API key or access token with a well-known prefix.
    ApiKey,
    /// A PEM private key header.
    PrivateKey,
}

/// What the client does when [`PiiScanner`] finds sensitive values in a request. Set it with
/// [`ClientBuilder::with_pii_policy`](crate::ClientBuilder::with_pii_policy).
///
/// The pin policies narrow routing for that request; when no allowed endpoint can serve it,
/// the call fails with `LlmError::ContentFiltered`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PiiPolicy {
    /// Requests are not scanned. The default.
    #[default]
    Disabled,
    /// If PII/secrets are detected, pin execution strictly to `local == true` endpoints.
    PinToLocalOnly,
    /// If PII/secrets are detected, restrict to `local == true || zdr == true` endpoints.
    PinToLocalOrZdr,
    /// Reject any request containing PII/secrets with `LlmError::ContentFiltered`.
    Block,
}

/// Deterministic, pattern-based PII and secret scanner for pre-egress routing gates.
///
/// It finds every occurrence (not just the first) of:
/// - API keys and tokens with well-known prefixes: OpenAI and Anthropic `sk-…`, AWS access
///   key ids `AKIA…`/`ASIA…`, GitHub `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_`/`github_pat_`, Slack
///   `xoxa-`/`xoxb-`/`xoxp-`/`xoxr-`, Google `AIza…`, Hugging Face `hf_…`;
/// - PEM private key headers;
/// - email addresses anywhere, including inside JSON strings and parentheses;
/// - US SSNs written `123-45-6789`, `123 45 6789` or `123456789`, excluding numbers the SSA
///   never issues (area 000, 666 or 9xx, group 00, serial 0000) and digits that are part of a
///   longer number;
/// - payment card numbers of 13 to 19 digits (spaces or dashes allowed) that pass the Luhn
///   check and start with 3, 4, 5 or 6.
///
/// Limits: it does not detect names, addresses, phone numbers, secrets without a known prefix,
/// or text inside images, audio, video or binary documents, and an attacker who wants to hide
/// a value (by splitting or encoding it) can. Treat it as a routing guard, not a DLP system.
#[derive(Debug, Default, Clone)]
pub struct PiiScanner;

static API_KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:^|[^A-Za-z0-9])((?:sk-[A-Za-z0-9_\-]{16,})|(?:(?:AKIA|ASIA)[0-9A-Z]{16})|(?:gh[pousr]_[A-Za-z0-9]{20,})|(?:github_pat_[A-Za-z0-9_]{20,})|(?:xox[abpr]-[A-Za-z0-9\-]{10,})|(?:AIza[0-9A-Za-z_\-]{30,})|(?:hf_[A-Za-z0-9]{30,}))",
    )
    .expect("valid API key regex")
});

static PRIVATE_KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----").expect("valid private key regex")
});

static EMAIL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}")
        .expect("valid email regex")
});

static CARD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d(?:[ \-]?\d){12,18}").expect("valid card regex"));

/// A decimal digit outside ASCII. The card rule treats every Unicode decimal digit as part of
/// a number, so text holding one takes the regex path; ASCII text takes the single pass.
static NON_ASCII_DIGIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^\D0-9]").expect("valid digit class regex"));

impl PiiScanner {
    /// Replace each complete user text block containing a match. Returns the
    /// number replaced. Run before routing and recording. Pair with Block for
    /// residual matches in tools, metadata or other roles. Never edit signed state.
    pub fn redact_user_text(req: &mut ChatRequest) -> usize {
        let mut count = 0;
        for message in &mut req.messages {
            if message.role != connectllm_core::Role::User {
                continue;
            }
            for block in &mut message.content {
                if let ContentBlock::Text { text, .. } = block {
                    let mut hits = Vec::new();
                    Self::scan_text(text, &mut hits);
                    if !hits.is_empty() {
                        *text = "[REDACTED]".into();
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// Scans everything in a chat request that is sent upstream: every content block of every
    /// message (text, reasoning, tool calls and results, text-like media and documents,
    /// message metadata), tool definitions, `extra_params`, MCP server configs, stop sequences
    /// and the response schema.
    pub fn scan_request(req: &ChatRequest) -> Vec<PiiKind> {
        let mut found = Vec::new();
        for msg in &req.messages {
            Self::scan_message(msg, &mut found);
        }
        for tool in &req.tools {
            Self::scan_tool(tool, &mut found);
        }
        for server in &req.mcp_servers {
            Self::scan_mcp_server(server, &mut found);
        }
        for text in [&req.cache_affinity_key, &req.previous_response_id]
            .into_iter()
            .flatten()
        {
            Self::scan_text(text, &mut found);
        }
        for (key, value) in &req.extra_params {
            Self::scan_text(key, &mut found);
            Self::scan_value(value, &mut found);
        }
        for stop in &req.stop_sequences {
            Self::scan_text(stop, &mut found);
        }
        if let Some(format) = &req.response_format
            && let Ok(value) = serde_json::to_value(format)
        {
            Self::scan_value(&value, &mut found);
        }
        found
    }

    /// Scans every string leaf (and object key) of an arbitrary JSON document, for example a
    /// raw pass-through request body.
    pub fn scan_json(value: &Value) -> Vec<PiiKind> {
        let mut found = Vec::new();
        Self::scan_value(value, &mut found);
        found
    }

    /// Scans one string and appends each kind found to `out`, unless `out` already holds it.
    pub fn scan_text(text: &str, out: &mut Vec<PiiKind>) {
        if PRIVATE_KEY.is_match(text) {
            push_unique(out, PiiKind::PrivateKey);
        }
        if contains_api_key(text) {
            push_unique(out, PiiKind::ApiKey);
        }
        if contains_ssn(text) {
            push_unique(out, PiiKind::Ssn);
        }
        if contains_credit_card(text) {
            push_unique(out, PiiKind::CreditCard);
        }
        if EMAIL.is_match(text) {
            push_unique(out, PiiKind::Email);
        }
    }

    fn scan_value(value: &Value, out: &mut Vec<PiiKind>) {
        match value {
            Value::String(s) => Self::scan_text(s, out),
            Value::Array(items) => {
                for item in items {
                    Self::scan_value(item, out);
                }
            }
            Value::Object(map) => {
                for (key, item) in map {
                    Self::scan_text(key, out);
                    Self::scan_value(item, out);
                }
            }
            // Numbers are skipped: ids, seeds and timestamps would read as SSNs.
            Value::Number(_) | Value::Null | Value::Bool(_) => {}
        }
    }

    fn scan_message(msg: &Message, out: &mut Vec<PiiKind>) {
        if let Some(name) = &msg.name {
            Self::scan_text(name, out);
        }
        for (key, value) in &msg.metadata {
            Self::scan_text(key, out);
            Self::scan_value(value, out);
        }
        for block in &msg.content {
            match block {
                ContentBlock::Text { text, .. } => Self::scan_text(text, out),
                ContentBlock::Reasoning(reasoning) => {
                    for text in reasoning.text.iter().chain(&reasoning.summary) {
                        Self::scan_text(text, out);
                    }
                }
                ContentBlock::ToolUse { name, input, .. } => {
                    Self::scan_text(name, out);
                    Self::scan_value(input, out);
                }
                ContentBlock::ToolResult { content, .. } => {
                    for c in content {
                        match c {
                            ToolResultContent::Text { text } => Self::scan_text(text, out),
                            ToolResultContent::Json { value } => Self::scan_value(value, out),
                            ToolResultContent::Media { source, .. } => {
                                Self::scan_media(source, out)
                            }
                            other => Self::scan_unknown(other, out),
                        }
                    }
                }
                ContentBlock::Media { source, .. } => Self::scan_media(source, out),
                ContentBlock::Compaction { .. } => {}
                other => Self::scan_unknown(other, out),
            }
        }
    }

    /// Scans a content kind this version does not know by its serialized form, so new kinds
    /// are scanned rather than skipped.
    fn scan_unknown(value: &impl Serialize, out: &mut Vec<PiiKind>) {
        if let Ok(value) = serde_json::to_value(value) {
            Self::scan_value(&value, out);
        }
    }

    /// Scans media whose bytes are text (plain text, JSON, CSV, Markdown, HTML, XML, …) and
    /// the URL of linked media. Binary media is skipped: random bytes match digit patterns
    /// too often to be useful.
    fn scan_media(source: &MediaSource, out: &mut Vec<PiiKind>) {
        match source {
            MediaSource::Bytes { mime_type, data } => {
                if is_text_mime(mime_type) {
                    Self::scan_text(&String::from_utf8_lossy(data), out);
                }
            }
            MediaSource::Url { url, .. } => Self::scan_text(url, out),
            MediaSource::ProviderFileRef { .. } => {}
            other => Self::scan_unknown(other, out),
        }
    }

    fn scan_tool(tool: &ToolDefinition, out: &mut Vec<PiiKind>) {
        Self::scan_text(&tool.name, out);
        if let Some(desc) = &tool.description {
            Self::scan_text(desc, out);
        }
        Self::scan_value(&tool.parameters, out);
    }

    fn scan_mcp_server(server: &McpServerConfig, out: &mut Vec<PiiKind>) {
        Self::scan_text(&server.server_label, out);
        Self::scan_text(&server.server_url, out);
        for tool in &server.allowed_tools {
            Self::scan_text(tool, out);
        }
        for value in server.headers.values() {
            Self::scan_text(value, out);
        }
        if let Some(token) = &server.authorization_token {
            Self::scan_text(token, out);
        }
    }
}

fn is_text_mime(mime: &str) -> bool {
    let mime = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    mime.starts_with("text/")
        || matches!(
            mime.as_str(),
            "application/json"
                | "application/xml"
                | "application/x-ndjson"
                | "application/jsonl"
                | "application/csv"
                | "application/yaml"
                | "application/x-yaml"
                | "application/javascript"
        )
        || mime.ends_with("+json")
        || mime.ends_with("+xml")
}

fn push_unique(out: &mut Vec<PiiKind>, kind: PiiKind) {
    if !out.contains(&kind) {
        out.push(kind);
    }
}

fn contains_api_key(s: &str) -> bool {
    API_KEY.captures_iter(s).any(|caps| {
        let token = &caps[1];
        // `sk-` also starts ordinary hyphenated words; real keys always contain a digit.
        !token.starts_with("sk-") || token.bytes().any(|b| b.is_ascii_digit())
    })
}

/// `true` when the match is not glued to more digits (or a dash-separated number) on either
/// side, so a 9-digit run inside a longer number is not taken for an SSN or card.
fn isolated(s: &str, start: usize, end: usize) -> bool {
    let bytes = s.as_bytes();
    let left_ok = start == 0 || {
        let b = bytes[start - 1];
        !b.is_ascii_digit() && !(b == b'-' && start >= 2 && bytes[start - 2].is_ascii_digit())
    };
    let right_ok = end == bytes.len() || {
        let b = bytes[end];
        !b.is_ascii_digit() && !(b == b'-' && bytes.get(end + 1).is_some_and(u8::is_ascii_digit))
    };
    left_ok && right_ok
}

/// Finds `123-45-6789`, `123 45 6789` or `123456789` in one pass over the ASCII digit runs.
///
/// A candidate must start a digit run (anything glued on the left fails [`isolated`]), so only
/// two run shapes qualify: exactly nine digits, or exactly three digits followed by a space or
/// dash, two digits, the same separator and four digits. Numbers in other scripts never
/// qualify: the area, group and serial must all be ASCII.
fn contains_ssn(s: &str) -> bool {
    let bytes = s.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    let number = |from: usize, len: usize| {
        bytes[from..from + len]
            .iter()
            .fold(0u16, |n, b| n * 10 + u16::from(b - b'0'))
    };
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while digit(i) {
            i += 1;
        }
        // `start..i` is a whole run of ASCII digits.
        let (group, serial, end) = match i - start {
            9 => (start + 3, start + 5, start + 9),
            3 if matches!(bytes.get(i), Some(b'-' | b' '))
                && digit(i + 1)
                && digit(i + 2)
                && bytes.get(i + 3) == bytes.get(i)
                && (i + 4..i + 8).all(digit) =>
            {
                (i + 1, i + 4, i + 8)
            }
            _ => continue,
        };
        if !isolated(s, start, end) {
            continue;
        }
        let area = number(start, 3);
        if area != 0 && area != 666 && area < 900 && number(group, 2) != 0 && number(serial, 4) != 0
        {
            return true;
        }
    }
    false
}

/// Finds 13 to 19 digit card numbers that pass the Luhn check, in one pass over ASCII text.
///
/// Digits joined by single spaces or dashes form one number; a number longer than 19 digits is
/// read in successive 19-digit pieces, as the card pattern's non-overlapping matches split it,
/// and each piece must also pass [`isolated`].
fn contains_credit_card(s: &str) -> bool {
    if !s.is_ascii() && NON_ASCII_DIGIT.is_match(s) {
        return contains_credit_card_unicode(s);
    }
    let bytes = s.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    // The number continues at `i` directly, or past one space or dash.
    let next_digit = |i: usize| {
        if digit(i) {
            Some(i)
        } else if matches!(bytes.get(i), Some(b' ' | b'-')) && digit(i + 1) {
            Some(i + 1)
        } else {
            None
        }
    };
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let mut piece = [0u8; 19];
        let mut len = 0;
        let start = i;
        let mut at = Some(i);
        while let Some(pos) = at
            && len < piece.len()
        {
            piece[len] = bytes[pos] - b'0';
            len += 1;
            i = pos + 1;
            at = next_digit(i);
        }
        if len >= 13 && isolated(s, start, i) && luhn_valid(&piece[..len]) {
            return true;
        }
        // A full piece may be followed by more of the same number: the next piece starts at
        // its next digit. Otherwise the number ended at `i`.
        if let Some(pos) = at {
            i = pos;
        }
    }
    false
}

/// The card rule as a regex over Unicode digits, for text that holds digits outside ASCII.
fn contains_credit_card_unicode(s: &str) -> bool {
    CARD.find_iter(s).any(|m| {
        if !isolated(s, m.start(), m.end()) {
            return false;
        }
        let digits: Vec<u8> = m
            .as_str()
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| b - b'0')
            .collect();
        (13..=19).contains(&digits.len()) && luhn_valid(&digits)
    })
}

fn luhn_valid(digits: &[u8]) -> bool {
    if !digits.iter().any(|&d| d != 0) || !matches!(digits.first(), Some(3..=6)) {
        return false;
    }
    let mut sum = 0u32;
    for (idx, &d) in digits.iter().rev().enumerate() {
        let mut v = d as u32;
        if idx % 2 == 1 {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
    }
    sum.is_multiple_of(10)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<PiiKind> {
        let mut out = Vec::new();
        PiiScanner::scan_text(text, &mut out);
        out
    }

    #[test]
    fn finds_keys_after_an_earlier_lookalike() {
        assert!(kinds("task-abc then sk-proj-AbCdEf0123456789xyz").contains(&PiiKind::ApiKey));
        assert!(kinds("aws ASIAABCDEFGHIJKLMNOP").contains(&PiiKind::ApiKey));
        assert!(kinds("t=github_pat_11ABCDEFG0123456789_abcdefghij").contains(&PiiKind::ApiKey));
        assert!(kinds("slack xoxp-1234567890-abcdef").contains(&PiiKind::ApiKey));
        assert!(kinds("anthropic sk-ant-api03-AbCdEf0123456789").contains(&PiiKind::ApiKey));
        assert!(kinds("AIzaSyA1234567890abcdefghijklmnopqrstu").contains(&PiiKind::ApiKey));
        // Hyphenated prose and lookalikes are not keys.
        assert!(kinds("the task-oriented sk-learn-compatible-pipeline").is_empty());
    }

    #[test]
    fn finds_emails_inside_json_and_parentheses() {
        assert!(kinds(r#"{"email":"alice@example.com"}"#).contains(&PiiKind::Email));
        assert!(kinds("(contact: bob.smith@corp.example.org)").contains(&PiiKind::Email));
    }

    #[test]
    fn finds_ssns_with_or_without_dashes() {
        assert!(kinds("ssn 123-45-6789").contains(&PiiKind::Ssn));
        assert!(kinds("ssn 123456789.").contains(&PiiKind::Ssn));
        assert!(kinds("ssn 123 45 6789").contains(&PiiKind::Ssn));
        for not_ssn in [
            "000-12-3456",
            "666-12-3456",
            "912-34-5678",
            "123-00-4567",
            "123-45-0000",
            "123-456789",
            "phone 555-123-4567",
            "order 12345678901",
        ] {
            assert!(!kinds(not_ssn).contains(&PiiKind::Ssn), "{not_ssn}");
        }
    }

    #[test]
    fn ssn_separators_must_match_and_the_number_must_stand_alone() {
        for ssn in [
            "x-123-45-6789",
            "123-45-6789-x",
            "665-45-6789",
            "667-45-6789",
            "899-45-6789",
            "001-01-0001",
            // Digits in other scripts next to the number are not part of it.
            "٣123456789",
            "123456789٣",
            "000-00-0000 then 123-45-6789",
        ] {
            assert!(contains_ssn(ssn), "{ssn}");
        }
        for not_ssn in [
            "123-45 6789",
            "123 45-6789",
            "1123-45-6789",
            "123-45-67890",
            "9-123-45-6789",
            "123-45-6789-1",
            "1234567890",
            "12345678",
            "12-345-6789",
            "123-4-56789",
            "900-45-6789",
            // Only ASCII digits count.
            "١٢٣-٤٥-٦٧٨٩",
        ] {
            assert!(!contains_ssn(not_ssn), "{not_ssn}");
        }
    }

    #[test]
    fn cards_need_13_to_19_luhn_digits_with_single_separators() {
        for card in [
            "4111111111111111",
            "4111 1111 1111 1111",
            "4111-1111-1111-1111",
            "x4111111111111111x",
            "4111111111111111-",
            "4222222222222",
            "6011000000000000001",
            "4111111111111111110",
            "378282246310005",
        ] {
            assert!(contains_credit_card(card), "{card}");
        }
        for not_card in [
            "422222222222",
            "60110000000000000010",
            "4111  1111 1111 1111",
            "4111 -1111-1111-1111",
            "4111111111111112",
            "0000000000000000",
            "7111111111111114",
            "2111111111111115",
            "4111111111111111-9",
            "9-4111111111111111",
        ] {
            assert!(!contains_credit_card(not_card), "{not_card}");
        }
    }

    #[test]
    fn long_card_runs_are_read_in_19_digit_pieces() {
        // The first 19 digits stand alone when a space follows them, not when a dash does.
        assert!(contains_credit_card("4111111111111111110 2345"));
        assert!(!contains_credit_card("4111111111111111110-2345"));
        assert!(!contains_credit_card("1234 4111111111111111110 2345"));
        // The second piece starts after the first 19 digits.
        assert!(contains_credit_card("1111111111111111111 4111111111111111"));
        assert!(!contains_credit_card(
            "1111111111111111111-4111111111111111"
        ));
    }

    #[test]
    fn cards_with_digits_from_other_scripts_keep_the_unicode_rule() {
        // A digit from another script joins the number but only ASCII digits are checked.
        assert!(contains_credit_card("411111111111 ٣ 1111"));
        assert!(contains_credit_card("٣4111111111111111"));
        assert!(!contains_credit_card("４111111111111111"));
    }

    #[test]
    fn scan_json_walks_every_string_leaf() {
        let body = serde_json::json!({
            "model": "gpt",
            "messages": [{"role": "user", "content": [{"type": "document", "source": {"data": "card 4111 1111 1111 1111"}}]}],
            "metadata": {"nested": ["x", {"deep": "ops@example.com"}]},
        });
        let found = PiiScanner::scan_json(&body);
        assert!(found.contains(&PiiKind::CreditCard));
        assert!(found.contains(&PiiKind::Email));
    }
}
