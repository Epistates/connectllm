use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Who wrote a [`Message`]. Serialized in snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Role {
    /// Instructions from the application. Providers with a separate system field (Anthropic,
    /// Gemini, Bedrock) receive it there.
    System,
    /// Instructions from the developer, OpenAI's successor to `system`. Sent as `developer`
    /// where the protocol has that role and as system instructions elsewhere.
    Developer,
    /// The end user's turn.
    User,
    /// The model's turn, including its tool calls and reasoning.
    Assistant,
    /// Results of tool calls, as [`ContentBlock::ToolResult`] blocks.
    Tool,
}

/// How long a prompt-cache entry should live. Serialized in snake_case (`"ephemeral5m"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CacheTtl {
    /// The provider's default lifetime (5 minutes on Anthropic).
    #[default]
    Default,
    /// Five minutes.
    Ephemeral5m,
    /// One hour, billed at a higher cache-write rate where the provider charges for it.
    Ephemeral1h,
}

/// A prompt-cache breakpoint: the prompt up to and including the block that carries it may be
/// cached.
///
/// Maps to Anthropic `cache_control`, Bedrock cache points and OpenAI
/// `prompt_cache_breakpoint` (on OpenAI and Azure endpoints that support explicit breakpoints).
/// Providers that only cache prefixes automatically ignore it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CacheControl {
    /// How long the cached prefix should live.
    pub ttl: CacheTtl,
    /// Explicit cache key or prefix hint for providers that name caches. Carried in the IR;
    /// the built-in adapters do not send it yet. For OpenAI's `prompt_cache_key`, use
    /// [`ChatRequest::cache_affinity_key`](crate::ChatRequest::cache_affinity_key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

impl CacheControl {
    /// A breakpoint with a 5-minute TTL.
    pub fn ephemeral_5m() -> Self {
        Self {
            ttl: CacheTtl::Ephemeral5m,
            key: None,
        }
    }

    /// A breakpoint with a 1-hour TTL.
    pub fn ephemeral_1h() -> Self {
        Self {
            ttl: CacheTtl::Ephemeral1h,
            key: None,
        }
    }

    /// Sets [`key`](Self::key).
    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.key = Some(key.into());
        self
    }

    /// Sets [`ttl`](Self::ttl).
    #[must_use]
    pub fn with_ttl(mut self, ttl: CacheTtl) -> Self {
        self.ttl = ttl;
        self
    }
}

/// Opaque provider-signed token required for lossless multi-turn tool and reasoning loops.
///
/// Reasoning signatures, encrypted reasoning and compaction items must be sent back exactly as
/// received on the next turn. Adapters replay a token only to a protocol that can read it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct OpaqueToken {
    /// The protocol that issued the token: `anthropic`, `open_responses`, `gemini` or
    /// `bedrock` for the built-in adapters.
    pub protocol: String,
    /// The token exactly as the provider sent it. Never parse or edit it.
    pub value: String,
    /// Provider id of the output item this token belongs to (OpenAI Responses `rs_…` reasoning
    /// item id), which the provider requires when the item is replayed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
}

impl OpaqueToken {
    /// A token issued by `protocol`, with no item id.
    pub fn new(protocol: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            protocol: protocol.into(),
            value: value.into(),
            item_id: None,
        }
    }

    /// Sets [`item_id`](Self::item_id).
    pub fn with_item_id(mut self, item_id: impl Into<String>) -> Self {
        self.item_id = Some(item_id.into());
        self
    }
}

/// The model's reasoning for one turn: its visible text or summary, and the opaque state the
/// provider needs to continue from it.
///
/// Keep reasoning blocks in the conversation history unchanged so the next turn can replay
/// them; dropping the signature breaks multi-turn tool use on Anthropic and Gemini.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReasoningBlock {
    /// Full reasoning trace (Anthropic thinking, Gemini thoughts, DeepSeek/Qwen R1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Provider-summarized CoT, one string per summary part in the provider's order (OpenAI
    /// Responses `summary_text` parts, Gemini Interactions thought summaries).
    ///
    /// Adapters replay the parts as they came, so keep them as they are. Use
    /// [`summary_text`](Self::summary_text) to read the summary as one string. Older JSON with
    /// a single string here reads as one part.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "summary_parts_serde::deserialize"
    )]
    pub summary: Vec<String>,
    /// Cryptographic or encrypted token needed for lossless multi-turn continuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<OpaqueToken>,
    /// True for Anthropic `redacted_thinking` blocks where `signature` carries the opaque payload.
    #[serde(default)]
    pub redacted: bool,
}

impl ReasoningBlock {
    /// A block holding only visible reasoning `text`, with no signature.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            summary: Vec::new(),
            signature: None,
            redacted: false,
        }
    }

    /// Text placed between summary parts by [`summary_text`](Self::summary_text). Gateway
    /// dialects that flatten a streamed summary use it too, so both read the same.
    pub const SUMMARY_PART_SEPARATOR: &'static str = "\n\n";

    /// The summary parts joined with [`SUMMARY_PART_SEPARATOR`](Self::SUMMARY_PART_SEPARATOR),
    /// or `None` when there are none or all are empty. For display; replay uses the parts.
    pub fn summary_text(&self) -> Option<String> {
        if self.summary.iter().all(String::is_empty) {
            return None;
        }
        Some(self.summary.join(Self::SUMMARY_PART_SEPARATOR))
    }
}

/// Reads [`ReasoningBlock::summary`] from an array of strings, or from the single string (or
/// null) that versions before 0.2 wrote.
mod summary_parts_serde {
    use serde::{Deserialize, Deserializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Parts {
        One(String),
        Many(Vec<String>),
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(match Option::<Parts>::deserialize(deserializer)? {
            None => Vec::new(),
            Some(Parts::One(text)) => vec![text],
            Some(Parts::Many(parts)) => parts,
        })
    }
}

/// The kind of media in a [`ContentBlock::Media`] or [`ToolResultContent::Media`]. Serialized
/// in snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MediaKind {
    /// A still image.
    Image,
    /// An audio clip.
    Audio,
    /// A video clip.
    Video,
    /// A document such as a PDF.
    Document,
}

mod base64_bytes_serde {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use bytes::Bytes;
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub(super) fn serialize<S>(bytes: &Bytes, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&STANDARD.encode(bytes))
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Bytes, D::Error>
    where
        D: Deserializer<'de>,
    {
        let encoded = String::deserialize(deserializer)?;
        let decoded = STANDARD
            .decode(encoded.as_bytes())
            .map_err(|err| D::Error::custom(format!("invalid base64 bytes: {err}")))?;
        Ok(Bytes::from(decoded))
    }
}

/// Where media content comes from.
///
/// Serialized as an object tagged by `source` in snake_case: `{"source": "bytes", …}`,
/// `{"source": "url", …}` or `{"source": "provider_file_ref", …}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
#[non_exhaustive]
pub enum MediaSource {
    /// The media inline. Uses `bytes::Bytes` for zero-copy cloning across retries, VCR, and
    /// chunking.
    Bytes {
        /// MIME type, such as `image/png` or `application/pdf`.
        mime_type: String,
        /// The raw bytes. Standard base64 in JSON.
        #[serde(with = "base64_bytes_serde")]
        data: Bytes,
    },
    /// Media the provider fetches from a URL.
    Url {
        /// The URL the provider fetches.
        url: String,
        /// MIME type, when the provider needs it and the URL does not imply it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    /// Pre-uploaded provider reference (OpenAI file_id, Anthropic file_id, Gemini Files URI).
    ProviderFileRef {
        /// The provider the file was uploaded to.
        provider: String,
        /// The provider's file id or URI.
        file_id: String,
        /// MIME type, when the provider needs it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
}

/// One part of a tool result. Serialized as an object tagged by `type` in snake_case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolResultContent {
    /// Plain text output.
    Text {
        /// The text.
        text: String,
    },
    /// Structured output. Sent as JSON text to providers that only take strings.
    Json {
        /// The value.
        value: Value,
    },
    /// Media output, such as a screenshot, for providers that accept media in tool results.
    Media {
        /// What kind of media it is.
        kind: MediaKind,
        /// Where it comes from.
        source: MediaSource,
        /// Fields of the provider's block that the IR does not model, unchanged (Anthropic
        /// `title`, `context` and `citations` on a document). The shape is the issuing
        /// protocol's; only the Anthropic adapters set and read it.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        extra: Map<String, Value>,
    },
    /// A provider-native part the IR does not model, kept verbatim: Anthropic's
    /// `search_result` and `tool_reference` blocks inside a tool result, for one.
    ///
    /// Adapters replay it unchanged to the same protocol and drop it with a warning for any
    /// other.
    Opaque {
        /// The wire protocol that produced the part, named as in [`OpaqueToken::protocol`].
        provider: String,
        /// The provider's part exactly as received.
        item: Value,
    },
}

/// A source reference attached to a span of generated text: a web result, a document passage
/// or a search result.
///
/// Anthropic returns these in the `citations` of a text block (web search, web fetch, search
/// results and document citations). They must go back exactly as received: models with
/// preserved thinking invalidate the thinking after an assistant turn that differs from what
/// the API returned. So the fields no one reads (`document_index`, `start_char_index`,
/// `encrypted_index` and whatever Anthropic adds next) stay in [`extra`](Self::extra) and are
/// written back verbatim. Only the protocol that issued a citation replays it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Citation {
    /// The protocol that issued the citation: `anthropic` for the built-in adapters.
    pub protocol: String,
    /// The citation's `type` on the wire, such as `web_search_result_location`,
    /// `char_location` or `search_result_location`.
    pub kind: String,
    /// The source's title, when the provider sends one as `title`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The source's URL, when the provider sends one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// The passage cited, when the provider sends it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_text: Option<String>,
    /// Every other field of the wire object, unchanged.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl Citation {
    /// A citation of `kind` issued by `protocol`, with no other fields.
    pub fn new(protocol: impl Into<String>, kind: impl Into<String>) -> Self {
        Self {
            protocol: protocol.into(),
            kind: kind.into(),
            ..Self::default()
        }
    }

    /// Reads a provider's citation object. Fields that are strings land in the typed fields
    /// and every other field, including a typed one that is not a string, in
    /// [`extra`](Self::extra), so [`to_wire`](Self::to_wire) gives the object back unchanged.
    /// `None` when `wire` is not an object.
    pub fn from_wire(protocol: impl Into<String>, wire: &Value) -> Option<Self> {
        fn take(fields: &mut Map<String, Value>, key: &str) -> Option<String> {
            if !fields.get(key)?.is_string() {
                return None;
            }
            match fields.remove(key) {
                Some(Value::String(s)) => Some(s),
                _ => None,
            }
        }
        let mut fields = wire.as_object()?.clone();
        let kind = take(&mut fields, "type").unwrap_or_default();
        let title = take(&mut fields, "title");
        let url = take(&mut fields, "url");
        let cited_text = take(&mut fields, "cited_text");
        Some(Self {
            protocol: protocol.into(),
            kind,
            title,
            url,
            cited_text,
            extra: fields,
        })
    }

    /// The citations in a wire `citations` array. Anything that is not an object is skipped.
    pub fn list_from_wire(protocol: &str, wire: &Value) -> Vec<Self> {
        wire.as_array()
            .map(|list| {
                list.iter()
                    .filter_map(|c| Self::from_wire(protocol, c))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The wire objects of the citations in `list` that `protocol` issued. A protocol replays
    /// only its own citations.
    pub fn list_to_wire(protocol: &str, list: &[Self]) -> Vec<Value> {
        list.iter()
            .filter(|c| c.protocol == protocol)
            .map(Self::to_wire)
            .collect()
    }

    /// The wire object: `type`, the typed fields that are set and [`extra`](Self::extra).
    pub fn to_wire(&self) -> Value {
        let mut obj = self.extra.clone();
        obj.insert("type".into(), Value::String(self.kind.clone()));
        for (key, value) in [
            ("title", &self.title),
            ("url", &self.url),
            ("cited_text", &self.cited_text),
        ] {
            if let Some(v) = value {
                obj.insert(key.into(), Value::String(v.clone()));
            }
        }
        Value::Object(obj)
    }
}

/// One ordered part of a [`Message`].
///
/// Serialized as an object tagged by `type` in snake_case (`{"type": "text", "text": …}`).
/// `Reasoning` puts the [`ReasoningBlock`] fields beside the tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContentBlock {
    /// Text.
    Text {
        /// The text.
        text: String,
        /// Cache breakpoint after this block, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
        /// Sources the text cites, in order. Keep them: Anthropic expects an assistant turn
        /// back exactly as it sent it. A protocol other than the one that issued a citation
        /// drops it.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        citations: Vec<Citation>,
        /// Fields of the provider's text block that the IR does not model, unchanged, so a
        /// field a provider adds later survives a round trip. The shape is the issuing
        /// protocol's (today only the Anthropic adapters set it); other protocols ignore it.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        extra: Map<String, Value>,
        /// The fields of the provider's output item that holds this text, other than its
        /// content: an OpenAI Responses `message` item's `id`, `status` and `phase` (which
        /// Codex sends with GPT-5 and later). Consecutive text blocks with the same item are
        /// the parts of one message. Only the OpenAI Responses adapter and the gateway's
        /// Responses dialect read it; other protocols ignore it. Kept apart from
        /// [`extra`](Self::Text::extra), which belongs to the text block itself.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        provider_item: Map<String, Value>,
    },
    /// The model's reasoning. Keep it in history so it can be replayed.
    Reasoning(ReasoningBlock),
    /// A tool call made by the model.
    ToolUse {
        /// The call id, which the matching [`ContentBlock::ToolResult`] quotes as
        /// `tool_use_id`.
        id: String,
        /// Name of the tool called, as in [`ToolDefinition::name`](crate::ToolDefinition::name).
        name: String,
        /// The call's arguments, normally a JSON object. Arguments that were not valid JSON
        /// are kept verbatim as a JSON string.
        input: Value,
        /// Optional provider item id (e.g. OpenAI Responses `fc_*` item id vs call_id).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_item_id: Option<String>,
        /// Fields of the provider's tool call block that the IR does not model, unchanged:
        /// Anthropic's `caller` (programmatic tool calling) and anything it adds later. The
        /// shape is the issuing protocol's; only the Anthropic adapters set and read it.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        extra: Map<String, Value>,
    },
    /// The result of a tool call, sent back to the model.
    ToolResult {
        /// The [`ContentBlock::ToolUse`] `id` this answers.
        tool_use_id: String,
        /// Whether the tool failed, so the model reads `content` as an error. Defaults to
        /// `false`.
        #[serde(default)]
        is_error: bool,
        /// The output, in order.
        content: Vec<ToolResultContent>,
        /// Cache breakpoint after this block, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
        /// Fields of the provider's `tool_result` block that the IR does not model, unchanged,
        /// so a field a provider adds later survives a round trip. The shape is the issuing
        /// protocol's; only the Anthropic adapters set and read it.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        extra: Map<String, Value>,
    },
    /// An image, audio clip, video or document.
    Media {
        /// What kind of media it is.
        kind: MediaKind,
        /// Where it comes from.
        source: MediaSource,
        /// Image detail level (`low`, `high` or `auto`). OpenAI sends it as `detail`; the
        /// Gemini API maps it to `mediaResolution` on Gemini 3 and later; other providers
        /// ignore it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        /// Cache breakpoint after this block, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
        /// Fields of the provider's `image` or `document` block that the IR does not model,
        /// unchanged: Anthropic's `title`, `context` and `citations` (`{"enabled": true}`) on a
        /// document, and anything it adds later. The shape is the issuing protocol's; only
        /// the Anthropic adapters set and read it (Bedrock Converse also reads `citations` and
        /// `context` from it).
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        extra: Map<String, Value>,
    },
    /// Opaque server-side context compaction item for lossless multi-turn replay.
    Compaction {
        /// The compacted context, replayed verbatim.
        token: OpaqueToken,
    },
    /// Offers a tool from this point of the conversation on. Only in a [`Role::System`]
    /// message, which Anthropic Messages then sends in place (see [`Message::clear_at`]); it
    /// cannot be turn-scoped. Protocols that cannot change tools mid-conversation fold it into
    /// the request's tool list and note it in the response's warnings. See
    /// [`ToolDefinition::defer_loading`](crate::ToolDefinition::defer_loading).
    ToolAddition {
        /// What is offered.
        tool: ToolOffer,
    },
    /// Withdraws a tool from this point of the conversation on. Only in a [`Role::System`]
    /// message; see [`ToolAddition`](Self::ToolAddition).
    ToolRemoval {
        /// The tool withdrawn.
        tool: ToolReference,
    },
    /// A provider-native block the IR does not model, kept verbatim: a server tool call or
    /// result (web search, code execution), an MCP call or listing, an approval request and
    /// so on.
    ///
    /// Keep it in history. Adapters replay it unchanged to the same protocol, which often
    /// needs it to continue the turn, and drop it with a warning for any other.
    Opaque {
        /// The wire protocol that produced the block, named as in
        /// [`OpaqueToken::protocol`]: `anthropic`, `open_responses`, `gemini` or `bedrock` for
        /// the built-in adapters. Only an adapter for the same protocol replays it.
        provider: String,
        /// The provider's block or output item exactly as received.
        item: Value,
    },
}

impl ContentBlock {
    /// A [`Text`](Self::Text) block with no cache breakpoint.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            cache_control: None,
            citations: Vec::new(),
            extra: Map::new(),
            provider_item: Map::new(),
        }
    }

    /// An [`Opaque`](Self::Opaque) block holding `item` from `provider`.
    pub fn opaque(provider: impl Into<String>, item: Value) -> Self {
        Self::Opaque {
            provider: provider.into(),
            item,
        }
    }

    /// A [`Text`](Self::Text) block followed by the cache breakpoint `cache_control`.
    pub fn text_cached(text: impl Into<String>, cache_control: CacheControl) -> Self {
        Self::Text {
            text: text.into(),
            cache_control: Some(cache_control),
            citations: Vec::new(),
            extra: Map::new(),
            provider_item: Map::new(),
        }
    }

    /// The fields of the wire block `wire` that are not in `known`: what to keep in the `extra`
    /// of a [`Text`](Self::Text) or [`ToolUse`](Self::ToolUse) block so it replays unchanged.
    /// Empty when `wire` is not an object.
    pub fn extra_from_wire(wire: &Value, known: &[&str]) -> Map<String, Value> {
        wire.as_object()
            .map(|obj| {
                obj.iter()
                    .filter(|(key, _)| !known.contains(&key.as_str()))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A [`ToolAddition`](Self::ToolAddition) that offers `tool`.
    pub fn tool_addition(tool: ToolOffer) -> Self {
        Self::ToolAddition { tool }
    }

    /// A [`ToolAddition`](Self::ToolAddition) that defines `definition` where it is added.
    pub fn add_tool(definition: crate::ToolDefinition) -> Self {
        Self::ToolAddition {
            tool: ToolOffer::Definition { definition },
        }
    }

    /// A [`ToolAddition`](Self::ToolAddition) that offers the declared tool `name`.
    pub fn offer_tool(name: impl Into<String>) -> Self {
        Self::ToolAddition {
            tool: ToolOffer::Reference {
                tool: ToolReference::tool(name),
            },
        }
    }

    /// A [`ToolRemoval`](Self::ToolRemoval) of the declared tool `name`.
    pub fn remove_tool(name: impl Into<String>) -> Self {
        Self::ToolRemoval {
            tool: ToolReference::tool(name),
        }
    }

    /// A [`Text`](Self::Text) block citing `citations`.
    pub fn text_with_citations(text: impl Into<String>, citations: Vec<Citation>) -> Self {
        Self::Text {
            text: text.into(),
            cache_control: None,
            citations,
            extra: Map::new(),
            provider_item: Map::new(),
        }
    }
}

/// A tool named in a tool change: what a [`ContentBlock::ToolAddition`] offers by name and a
/// [`ContentBlock::ToolRemoval`] withdraws. Serialized as an object tagged by `type` in
/// snake_case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolReference {
    /// A tool declared in the request's tools (Anthropic `tool_reference`).
    Tool {
        /// The tool's name.
        name: String,
    },
    /// One tool of an MCP connector server (`mcp_tool_reference`).
    McpTool {
        /// The MCP server's name.
        server_name: String,
        /// The tool's name.
        name: String,
    },
    /// Every tool of an MCP connector server (`mcp_toolset_reference`).
    McpToolset {
        /// The MCP server's name.
        server_name: String,
    },
}

impl ToolReference {
    /// A reference to the declared tool `name`.
    pub fn tool(name: impl Into<String>) -> Self {
        Self::Tool { name: name.into() }
    }

    /// The Anthropic wire object: `{"type": "tool_reference", "name": …}`,
    /// `mcp_tool_reference` or `mcp_toolset_reference`.
    pub fn to_wire(&self) -> Value {
        match self {
            Self::Tool { name } => serde_json::json!({"type": "tool_reference", "name": name}),
            Self::McpTool { server_name, name } => serde_json::json!({
                "type": "mcp_tool_reference", "server_name": server_name, "name": name
            }),
            Self::McpToolset { server_name } => serde_json::json!({
                "type": "mcp_toolset_reference", "server_name": server_name
            }),
        }
    }

    /// Reads an Anthropic wire reference. `None` when `wire` is not one of the three forms.
    pub fn from_wire(wire: &Value) -> Option<Self> {
        let text = |key: &str| wire.get(key).and_then(Value::as_str).map(str::to_string);
        match wire.get("type").and_then(Value::as_str)? {
            "tool_reference" => Some(Self::Tool {
                name: text("name")?,
            }),
            "mcp_tool_reference" => Some(Self::McpTool {
                server_name: text("server_name")?,
                name: text("name")?,
            }),
            "mcp_toolset_reference" => Some(Self::McpToolset {
                server_name: text("server_name")?,
            }),
            _ => None,
        }
    }
}

/// What a [`ContentBlock::ToolAddition`] offers. Serialized as an object tagged by `type` in
/// snake_case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolOffer {
    /// A tool already declared in the request's tools, by name. A tool declared with
    /// [`defer_loading`](crate::ToolDefinition::defer_loading) becomes available from here on.
    Reference {
        /// The tool to offer.
        tool: ToolReference,
    },
    /// A new tool, defined where it is added (Anthropic `tool_definition`).
    Definition {
        /// The tool.
        definition: crate::ToolDefinition,
    },
    /// A definition the IR does not model, kept verbatim: an `mcp_toolset`, or a tool with
    /// fields a [`ToolDefinition`](crate::ToolDefinition) has no place for.
    Raw {
        /// The `definition` object exactly as sent.
        definition: Value,
    },
}

/// How long an in-place system message (see [`Message::clear_at`]) stays in the prompt.
/// Serialized in snake_case.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ClearAt {
    /// For the rest of the conversation.
    #[default]
    Never,
    /// Until the next user message, which clears it: a reminder for one turn. Text only.
    NextUserMessage,
}

impl ClearAt {
    /// The wire name: `never` or `next_user_message`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Never => "never",
            Self::NextUserMessage => "next_user_message",
        }
    }
}

/// One turn of a conversation: a role and its ordered content blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Message {
    /// Who wrote the turn.
    pub role: Role,
    /// The turn's content, in order.
    pub content: Vec<ContentBlock>,
    /// Participant name, sent as OpenAI Chat's `name` field and used as the function name of a
    /// Gemini tool response when the call id is unknown. Other protocols ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Application data kept with the message. It is never sent to a provider, but the
    /// engine's PII policy scans it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
    /// Marks a [`Role::System`] message as a mid-conversation system message: operator
    /// instructions sent where they are in the conversation, instead of with the rest of the
    /// system prompt. `None` is an ordinary system message.
    ///
    /// Anthropic Messages sends it as a `role: "system"` entry in `messages`, so a change of
    /// instructions only adds to the conversation and the thinking already in it stays valid
    /// (see [`ModelCapabilities::preserved_thinking`](crate::ModelCapabilities::preserved_thinking)).
    /// [`ClearAt::NextUserMessage`] needs a beta, which the adapter adds. Place it right after a
    /// user turn; the provider rejects other positions. A system message that holds
    /// [`ContentBlock::ToolAddition`] or [`ContentBlock::ToolRemoval`] blocks is always sent in
    /// place, whether or not this is set, and cannot be turn-scoped. Models that don't accept it (see
    /// [`DegradationPolicy`](crate::DegradationPolicy)), Bedrock Converse and every other
    /// protocol treat it as an ordinary system message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_at: Option<ClearAt>,
}

impl Message {
    /// A message from `role` with `content`, no name and no metadata.
    pub fn new(role: Role, content: Vec<ContentBlock>) -> Self {
        Self {
            role,
            content,
            name: None,
            metadata: BTreeMap::new(),
            clear_at: None,
        }
    }

    /// A [`Role::System`] message holding `text`.
    pub fn system(text: impl Into<String>) -> Self {
        Self::new(Role::System, vec![ContentBlock::text(text)])
    }

    /// A mid-conversation [`Role::System`] message holding `text`, which stays for the rest of
    /// the conversation. See [`clear_at`](Self::clear_at).
    pub fn system_in_place(text: impl Into<String>) -> Self {
        Self::system(text).with_clear_at(ClearAt::Never)
    }

    /// A mid-conversation [`Role::System`] message holding `text` that the next user message
    /// clears: a reminder for one turn. See [`clear_at`](Self::clear_at).
    pub fn system_reminder(text: impl Into<String>) -> Self {
        Self::system(text).with_clear_at(ClearAt::NextUserMessage)
    }

    /// A mid-conversation [`Role::System`] message that changes the tools: it holds `changes`,
    /// which are [`ContentBlock::ToolAddition`] and [`ContentBlock::ToolRemoval`] blocks (and
    /// may hold text). It stays for the rest of the conversation. See
    /// [`ToolDefinition::defer_loading`](crate::ToolDefinition::defer_loading).
    pub fn system_tool_changes(changes: Vec<ContentBlock>) -> Self {
        Self::new(Role::System, changes).with_clear_at(ClearAt::Never)
    }

    /// A [`Role::Developer`] message holding `text`.
    pub fn developer(text: impl Into<String>) -> Self {
        Self::new(Role::Developer, vec![ContentBlock::text(text)])
    }

    /// A [`Role::User`] message holding `text`.
    pub fn user(text: impl Into<String>) -> Self {
        Self::new(Role::User, vec![ContentBlock::text(text)])
    }

    /// A [`Role::Assistant`] message holding `text`.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::new(Role::Assistant, vec![ContentBlock::text(text)])
    }

    /// A [`Role::Tool`] message answering tool call `tool_use_id` with `text`.
    pub fn tool_result(tool_use_id: impl Into<String>, text: impl Into<String>) -> Self {
        Self::new(
            Role::Tool,
            vec![ContentBlock::ToolResult {
                tool_use_id: tool_use_id.into(),
                is_error: false,
                content: vec![ToolResultContent::Text { text: text.into() }],
                cache_control: None,
                extra: Map::new(),
            }],
        )
    }

    /// Puts a cache breakpoint on the last content block. Does nothing when the last block is
    /// reasoning, a tool call, a compaction item or an opaque block, which cannot carry one, or when the
    /// message is empty.
    pub fn with_cache_control(mut self, cache_control: CacheControl) -> Self {
        if let Some(last) = self.content.last_mut() {
            match last {
                ContentBlock::Text {
                    cache_control: slot,
                    ..
                }
                | ContentBlock::ToolResult {
                    cache_control: slot,
                    ..
                }
                | ContentBlock::Media {
                    cache_control: slot,
                    ..
                } => *slot = Some(cache_control),
                ContentBlock::Reasoning(_)
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolAddition { .. }
                | ContentBlock::ToolRemoval { .. }
                | ContentBlock::Compaction { .. }
                | ContentBlock::Opaque { .. } => {}
            }
        }
        self
    }

    /// Whether this message is sent in place in the conversation rather than joining the
    /// system prompt: a [`Role::System`] message with [`clear_at`](Self::clear_at) set or
    /// holding a tool change.
    pub fn is_in_place_system(&self) -> bool {
        self.role == Role::System
            && (self.clear_at.is_some()
                || self.content.iter().any(|b| {
                    matches!(
                        b,
                        ContentBlock::ToolAddition { .. } | ContentBlock::ToolRemoval { .. }
                    )
                }))
    }

    /// Sets [`clear_at`](Self::clear_at).
    #[must_use]
    pub fn with_clear_at(mut self, clear_at: ClearAt) -> Self {
        self.clear_at = Some(clear_at);
        self
    }

    /// Sets [`name`](Self::name).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}
