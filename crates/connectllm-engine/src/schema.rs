//! JSON Schema normalization for providers' structured-output subsets.
//!
//! Adapters call these when they send a `ResponseFormat::JsonSchema` natively. They are public
//! so callers can see, or pre-apply, the schema a provider will actually receive.

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use connectllm_core::{
    CapabilityLevel, DegradationPolicy, LlmError, ModelCapabilities, ResponseFormat, WireProtocol,
};
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use serde_json::Map;
use serde_json::Value;

/// How an adapter carries a request's `ResponseFormat` to its provider.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SchemaPlan {
    NoSchema,
    JsonObject,
    NativeSchema(Value),
    EmulatedTool {
        name: String,
        description: Option<String>,
        schema: Value,
    },
    PromptHint(Value),
}

/// The system instruction that asks for JSON matching `schema`, for providers without native
/// structured output ([`SchemaPlan::PromptHint`]).
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn prompt_hint(schema: &Value) -> String {
    format!(
        "You MUST respond ONLY with valid JSON conforming strictly to this JSON Schema: {schema}"
    )
}

/// Normalizes a JSON Schema to satisfy OpenAI's `strict: true` subset: every object schema
/// (at any depth, including `items`, `anyOf`/`oneOf`/`allOf` branches and `$defs`) gets
/// `additionalProperties: false` and all its `properties` keys in `required`.
///
/// Returns a normalized copy. It currently never fails; the `Result` leaves room for schemas
/// that cannot be made strict.
pub fn normalize_for_openai_strict(schema: &Value) -> Result<Value, String> {
    let mut cloned = schema.clone();
    normalize_openai_node(&mut cloned)?;
    Ok(cloned)
}

fn normalize_openai_node(node: &mut Value) -> Result<(), String> {
    let Some(obj) = node.as_object_mut() else {
        return Ok(());
    };

    let is_object = obj
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "object")
        || obj.contains_key("properties");

    if is_object {
        obj.insert("additionalProperties".to_string(), Value::Bool(false));
        if let Some(props) = obj.get("properties").and_then(Value::as_object) {
            let required: Vec<Value> = props.keys().cloned().map(Value::String).collect();
            obj.insert("required".to_string(), Value::Array(required));
        }
    }

    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for (_, child) in props.iter_mut() {
            normalize_openai_node(child)?;
        }
    }
    if let Some(items) = obj.get_mut("items") {
        normalize_openai_node(items)?;
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(key).and_then(Value::as_array_mut) {
            for child in arr {
                normalize_openai_node(child)?;
            }
        }
    }
    for defs_key in ["$defs", "definitions"] {
        if let Some(defs) = obj.get_mut(defs_key).and_then(Value::as_object_mut) {
            for (_, child) in defs.iter_mut() {
                normalize_openai_node(child)?;
            }
        }
    }

    Ok(())
}

/// Strips JSON Schema keywords rejected by Gemini's OpenAPI schema subset
/// (`$schema`, `$id`, `additionalProperties`, `default`), returning a copy.
///
/// It recurses through `properties`, `items` and `anyOf`/`oneOf`/`allOf`, but not into
/// `$defs` or `definitions`. The Gemini and Vertex adapters apply it to models before
/// Gemini 3, which accept full JSON Schema.
pub fn normalize_for_gemini(schema: &Value) -> Value {
    let mut cloned = schema.clone();
    normalize_gemini_node(&mut cloned);
    cloned
}

fn normalize_gemini_node(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    for forbidden in ["$schema", "$id", "additionalProperties", "default"] {
        obj.remove(forbidden);
    }
    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for (_, child) in props.iter_mut() {
            normalize_gemini_node(child);
        }
    }
    if let Some(items) = obj.get_mut("items") {
        normalize_gemini_node(items);
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get_mut(key).and_then(Value::as_array_mut) {
            for child in arr {
                normalize_gemini_node(child);
            }
        }
    }
}

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn preflight_response_format(
    protocol: WireProtocol,
    endpoint: &str,
    model: &str,
    capabilities: Option<&ModelCapabilities>,
    format: Option<&ResponseFormat>,
    degradation: DegradationPolicy,
    warnings: &mut Vec<String>,
) -> Result<SchemaPlan, LlmError> {
    let Some(format) = format else {
        return Ok(SchemaPlan::NoSchema);
    };

    match format {
        ResponseFormat::Text => Ok(SchemaPlan::NoSchema),
        ResponseFormat::JsonObject => Ok(SchemaPlan::JsonObject),
        ResponseFormat::JsonSchema {
            name,
            description,
            schema,
            strict,
        } => {
            let level = capabilities
                .map(|c| c.json_schema)
                .unwrap_or_else(|| default_json_schema_level(protocol));

            match level {
                CapabilityLevel::Native => {
                    let normalized = match protocol {
                        WireProtocol::OpenResponses | WireProtocol::OpenAiChat => {
                            if *strict {
                                normalize_for_openai_strict(schema)
                                    .map_err(LlmError::invalid_request)?
                            } else {
                                schema.clone()
                            }
                        }
                        WireProtocol::GeminiGenerate | WireProtocol::VertexGenerate => {
                            let m = model.strip_prefix("models/").unwrap_or(model);
                            if m.starts_with("gemini-3") || m.starts_with("gemini-4") {
                                schema.clone()
                            } else {
                                normalize_for_gemini(schema)
                            }
                        }
                        _ => schema.clone(),
                    };
                    Ok(SchemaPlan::NativeSchema(normalized))
                }
                CapabilityLevel::Emulated => match degradation {
                    DegradationPolicy::Emulate | DegradationPolicy::WarnAndDrop => {
                        if matches!(degradation, DegradationPolicy::WarnAndDrop) {
                            warnings.push(format!(
                                "json_schema `{name}` emulated via forced tool use on `{endpoint}`"
                            ));
                        }
                        Ok(SchemaPlan::EmulatedTool {
                            name: name.clone(),
                            description: description.clone(),
                            schema: ensure_object_schema(schema),
                        })
                    }
                    // Strict, and any newer policy.
                    _ => Err(LlmError::unsupported(
                        "native json_schema".to_string(),
                        endpoint.to_string(),
                        model.to_string(),
                    )),
                },
                CapabilityLevel::BestEffort => match degradation {
                    DegradationPolicy::Emulate | DegradationPolicy::WarnAndDrop => {
                        warnings.push(format!(
                            "json_schema `{name}` downgraded to prompt-hint on `{endpoint}`"
                        ));
                        Ok(SchemaPlan::PromptHint(schema.clone()))
                    }
                    // Strict, and any newer policy.
                    _ => Err(LlmError::unsupported(
                        "native json_schema".to_string(),
                        endpoint.to_string(),
                        model.to_string(),
                    )),
                },
                // Unsupported, and any newer level.
                _ => match degradation {
                    DegradationPolicy::WarnAndDrop => {
                        warnings.push(format!(
                            "json_schema `{name}` dropped on unsupported endpoint `{endpoint}`"
                        ));
                        Ok(SchemaPlan::NoSchema)
                    }
                    // Strict, Emulate (nothing emulates an unsupported schema), and any newer
                    // policy.
                    _ => Err(LlmError::unsupported(
                        "json_schema".to_string(),
                        endpoint.to_string(),
                        model.to_string(),
                    )),
                },
            }
        }
        _ => Err(crate::protocols::unknown_input(
            "response format",
            endpoint,
            model,
        )),
    }
}

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn default_json_schema_level(protocol: WireProtocol) -> CapabilityLevel {
    match protocol {
        WireProtocol::OpenResponses
        | WireProtocol::OpenAiChat
        | WireProtocol::GeminiGenerate
        | WireProtocol::GeminiInteractions
        | WireProtocol::VertexGenerate
        | WireProtocol::LlamaCppNative
        | WireProtocol::VllmNative => CapabilityLevel::Native,
        WireProtocol::AnthropicMessages
        | WireProtocol::BedrockConverse
        | WireProtocol::BedrockInvoke => CapabilityLevel::Emulated,
        WireProtocol::OllamaNative | WireProtocol::LmStudioNative | WireProtocol::Custom => {
            CapabilityLevel::BestEffort
        }
        _ => CapabilityLevel::BestEffort,
    }
}

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn ensure_object_schema(schema: &Value) -> Value {
    if schema.is_object() {
        schema.clone()
    } else {
        let mut map = Map::new();
        map.insert("type".to_string(), Value::String("object".to_string()));
        Value::Object(map)
    }
}
