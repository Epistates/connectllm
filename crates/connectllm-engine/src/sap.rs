//! Schema-aligned parsing: recovering JSON from model output that is not clean JSON.
//!
//! Models asked for JSON often wrap it in a markdown code fence, surround it with prose, or
//! leave trailing commas. [`extract_json_value`] and [`parse_typed`] strip fences, find the
//! bracketed spans in the text, repair trailing commas and parse. Use them on text from
//! providers without native structured output, or when a schema was downgraded to a prompt
//! hint.

use serde::de::DeserializeOwned;
use serde_json::Value;
use thiserror::Error;

/// Why model output could not be parsed as JSON.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SapError {
    /// The text holds no `{...}` or `[...]` span.
    #[error("no JSON object or array found in model output")]
    NoJsonFound,
    /// No candidate span parsed (or, for [`parse_typed`], deserialized as the target type),
    /// even after repair. Holds the first error seen.
    #[error("JSON parse error after recovery: {0}")]
    InvalidJson(#[from] serde_json::Error),
}

/// Upper bound on bracketed candidates examined, so prose full of brackets stays linear-ish.
const MAX_CANDIDATES: usize = 64;

/// Best-effort Schema-Aligned Parsing (SAP) inspired by BAML:
/// extracts and repairs common LLM formatting artifacts (markdown code fences,
/// leading/trailing conversational prose, and trailing commas).
///
/// When the text holds several bracketed spans (`"See [1]. {\"a\":1}"`), each top-level span is
/// tried in order and the first that parses as a JSON object wins; if none is an object, the
/// first span that parses at all is returned.
pub fn extract_json_value(raw: &str) -> Result<Value, SapError> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(v);
    }

    let unfenced = strip_markdown_fence(trimmed);
    if let Ok(v) = serde_json::from_str::<Value>(unfenced) {
        return Ok(v);
    }

    let mut first_parsed = None;
    let mut first_error = None;
    for slice in json_candidates(unfenced) {
        match parse_with_repair(slice) {
            Ok(v) if v.is_object() => return Ok(v),
            Ok(v) => {
                first_parsed.get_or_insert(v);
            }
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    match (first_parsed, first_error) {
        (Some(v), _) => Ok(v),
        (None, Some(err)) => Err(SapError::InvalidJson(err)),
        (None, None) => Err(SapError::NoJsonFound),
    }
}

/// Parses `raw` into `T`, trying the whole text, then each bracketed span in order, and
/// returning the first that deserializes as `T`. Objects are tried before other spans because
/// serde also accepts a sequence for a struct, so a struct target picks the object and a
/// `Vec<T>` target picks the array.
pub fn parse_typed<T: DeserializeOwned>(raw: &str) -> Result<T, SapError> {
    let trimmed = raw.trim();
    let unfenced = strip_markdown_fence(trimmed);
    let parsed: Vec<Value> = [trimmed, unfenced]
        .into_iter()
        .chain(json_candidates(unfenced))
        .filter_map(|slice| parse_with_repair(slice).ok())
        .collect();
    let mut first_error = None;
    let objects_first = parsed
        .iter()
        .filter(|v| v.is_object())
        .chain(parsed.iter().filter(|v| !v.is_object()));
    for value in objects_first {
        match serde_json::from_value::<T>(value.clone()) {
            Ok(v) => return Ok(v),
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    let val = extract_json_value(raw)?;
    match serde_json::from_value(val) {
        Ok(v) => Ok(v),
        Err(err) => Err(SapError::InvalidJson(first_error.unwrap_or(err))),
    }
}

fn parse_with_repair(slice: &str) -> Result<Value, serde_json::Error> {
    serde_json::from_str::<Value>(slice)
        .or_else(|_| serde_json::from_str::<Value>(&strip_trailing_commas(slice)))
}

/// Yields each top-level bracketed span in order. Spans nested inside an earlier balanced span
/// are skipped, so `[{"a":1}]` yields the array only.
fn json_candidates(s: &str) -> impl Iterator<Item = &str> {
    let mut from = 0usize;
    let mut yielded = 0usize;
    std::iter::from_fn(move || {
        if yielded >= MAX_CANDIDATES {
            return None;
        }
        let start = from + s[from..].find(['{', '['])?;
        let slice = extract_balanced_json_slice(&s[start..])?;
        yielded += 1;
        from = if slice.ends_with(['}', ']']) && slice.len() > 1 {
            start + slice.len()
        } else {
            start + 1
        };
        Some(slice)
    })
}

fn strip_markdown_fence(s: &str) -> &str {
    let Some(fence_start) = s.find("```") else {
        return s;
    };
    let after_open = &s[fence_start + 3..];
    let body_start = after_open.find('\n').map(|nl| nl + 1).unwrap_or(0);
    let body = &after_open[body_start..];
    if let Some(fence_end) = body.rfind("```") {
        body[..fence_end].trim()
    } else {
        body.trim()
    }
}

fn extract_balanced_json_slice(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut start_idx = None;
    let mut open_char = b'{';
    let mut close_char = b'}';

    for (i, &b) in bytes.iter().enumerate() {
        if b == b'{' || b == b'[' {
            start_idx = Some(i);
            open_char = b;
            close_char = if b == b'{' { b'}' } else { b']' };
            break;
        }
    }

    let start = start_idx?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (rel, &b) in bytes[start..].iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }

        if b == b'"' {
            in_string = true;
        } else if b == open_char {
            depth += 1;
        } else if b == close_char {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(&s[start..=start + rel]);
            }
        }
    }

    Some(&s[start..])
}

fn strip_trailing_commas(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if ch == '"' {
            in_string = true;
            out.push(ch);
            i += 1;
            continue;
        }

        if ch == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                i += 1;
                continue;
            }
        }

        out.push(ch);
        i += 1;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_object_after_bracketed_citation() {
        let v = extract_json_value("See [1]. {\"a\":1}").unwrap();
        assert_eq!(v, serde_json::json!({"a": 1}));
        let v = extract_json_value("Sources [1][2]: result {\"a\":[1,2,],} done").unwrap();
        assert_eq!(v, serde_json::json!({"a": [1, 2]}));
    }

    #[test]
    fn keeps_top_level_array_and_typed_root() {
        let v = extract_json_value("here: [{\"a\":1}] ok").unwrap();
        assert_eq!(v, serde_json::json!([{"a": 1}]));

        #[derive(serde::Deserialize, Debug, PartialEq)]
        struct Score {
            score: u8,
        }
        let typed: Score = parse_typed("ref [3] then {\"score\": 7}").unwrap();
        assert_eq!(typed, Score { score: 7 });
        let list: Vec<u8> = parse_typed("{\"note\":1} then [4,5]").unwrap();
        assert_eq!(list, vec![4, 5]);
    }

    #[test]
    fn reports_no_json() {
        assert!(matches!(
            extract_json_value("plain prose"),
            Err(SapError::NoJsonFound)
        ));
    }
}
