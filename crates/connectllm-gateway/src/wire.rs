//! Admission and translation use one JSON tree. Reject duplicate fields before forwarding
//! raw bytes so a second parser cannot select a different model, limit or tool argument.
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::fmt;

struct Unique(Value);
struct JsonVisitor;

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(JsonVisitor)
    }
}
impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Unique;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON with unique object fields")
    }
    fn visit_unit<E>(self) -> Result<Unique, E> {
        Ok(Unique(Value::Null))
    }
    fn visit_bool<E>(self, v: bool) -> Result<Unique, E> {
        Ok(Unique(v.into()))
    }
    fn visit_i64<E>(self, v: i64) -> Result<Unique, E> {
        Ok(Unique(v.into()))
    }
    fn visit_u64<E>(self, v: u64) -> Result<Unique, E> {
        Ok(Unique(v.into()))
    }
    fn visit_f64<E>(self, v: f64) -> Result<Unique, E> {
        Ok(Unique(v.into()))
    }
    fn visit_str<E>(self, v: &str) -> Result<Unique, E> {
        Ok(Unique(v.into()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Unique, A::Error> {
        let mut array = Vec::new();
        while let Some(Unique(v)) = seq.next_element()? {
            array.push(v);
        }
        Ok(Unique(Value::Array(array)))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Unique, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if fields.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON field"));
            }
            let Unique(value) = map.next_value()?;
            fields.insert(key, value);
        }
        Ok(Unique(Value::Object(fields)))
    }
}
pub(super) fn decode(body: &[u8]) -> Result<Value, String> {
    let Unique(v) = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if !v.is_object() {
        return Err("expected a JSON object".into());
    }
    for path in [
        "/max_tokens",
        "/max_output_tokens",
        "/max_completion_tokens",
        "/dimensions",
        "/outputDimensionality",
        "/generationConfig/maxOutputTokens",
        "/thinking/budget_tokens",
        "/top_n",
        "/top_k",
    ] {
        if let Some(n) = v.pointer(path)
            && !n
                .as_u64()
                .is_some_and(|n| n > 0 && n <= u64::from(u32::MAX))
        {
            return Err(format!("expected positive 32-bit integer at {path}"));
        }
    }
    if v.get("stream").is_some_and(|b| !b.is_boolean()) {
        return Err("expected boolean stream".into());
    }
    if v.get("max_tokens").is_some() && v.get("max_completion_tokens").is_some() {
        return Err("conflicting token limits".into());
    }
    if v.get("model").is_some_and(|m| {
        m.as_str()
            .is_none_or(|s| s.trim().is_empty() || s.len() > 512 || s.chars().any(char::is_control))
    }) {
        return Err("invalid model identifier".into());
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_ambiguous_model_or_quantity() {
        for case in [
            r#"{"model":"m","mo\u0064el":"x"}"#,
            r#"{"x":{"a":1,"a":2}}"#,
            r#"{"max_tokens":1.2}"#,
            r#"{"dimensions":"256"}"#,
            r#"{"max_tokens":1,"max_completion_tokens":2}"#,
            r#"{"generationConfig":{"maxOutputTokens":-1}}"#,
        ] {
            assert!(decode(case.as_bytes()).is_err(), "{case}");
        }
    }
}
