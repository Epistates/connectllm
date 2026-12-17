use crate::{
    CacheControl, ChatResponse, ContentBlock, ErrorDisposition, Message, ResponseMeta, Role, Usage,
};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn default_true() -> bool {
    true
}

/// The shape the model's text output must take. Serialized as an object tagged by `type` in
/// snake_case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResponseFormat {
    /// Free text (the default when no format is set).
    Text,
    /// Any valid JSON object (OpenAI JSON mode).
    JsonObject,
    /// JSON matching `schema`. Native on OpenAI and Gemini; emulated with a forced tool call
    /// on Anthropic and Bedrock, subject to the call's
    /// [`DegradationPolicy`].
    JsonSchema {
        /// Name of the schema, sent to providers that require one.
        name: String,
        /// What the output represents, for the model to read.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// The JSON Schema. Adapters rewrite it to the subset each provider accepts.
        schema: Value,
        /// Strict mode (OpenAI `strict: true` / constrained decoding). Defaults to `true` when
        /// absent from JSON.
        #[serde(default = "default_true")]
        strict: bool,
    },
}

/// What to do when the target model lacks a capability the request uses. Serialized in
/// snake_case.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DegradationPolicy {
    /// Fail preflight with [`LlmError::UnsupportedCapability`](crate::LlmError::UnsupportedCapability)
    /// if native support is missing, before anything is sent.
    #[default]
    Strict,
    /// Allow emulation where a translation exists: JSON Schema through a forced tool call, or
    /// as a prompt hint for a best-effort model. Inputs with no emulation fail as under
    /// `Strict` on most adapters; some drop them with a warning.
    Emulate,
    /// Emulate where possible and otherwise drop unsupported optional knobs (e.g., reasoning
    /// or logprobs), recording each change in
    /// [`ResponseMeta::warnings`](crate::ResponseMeta::warnings).
    WarnAndDrop,
}

/// How much the model should reason before answering.
///
/// Serialized and parsed with the wire names from [`as_str`](Self::as_str). Adapters map it to
/// OpenAI `reasoning.effort`, an Anthropic thinking effort or budget, or a Gemini thinking
/// level or budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// No reasoning, where the model allows turning it off.
    None,
    /// The least reasoning short of none (OpenAI `minimal`). Adapters for providers without
    /// this level send their lowest one (Anthropic `low`, a small Gemini 2.5 thinking budget).
    Minimal,
    /// Low effort.
    Low,
    /// Medium effort.
    Medium,
    /// High effort.
    High,
    /// Extra-high effort. Serialized as `xhigh`.
    #[serde(rename = "xhigh")]
    XHigh,
    /// The most the model offers.
    Max,
}

impl ReasoningEffort {
    /// The wire name OpenAI, Anthropic and the serde form share: `none`, `minimal`, `low`,
    /// `medium`, `high`, `xhigh` or `max`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = crate::LlmError;

    /// Parses a wire name ([`ReasoningEffort::as_str`]), ignoring ASCII case.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        [
            Self::None,
            Self::Minimal,
            Self::Low,
            Self::Medium,
            Self::High,
            Self::XHigh,
            Self::Max,
        ]
        .into_iter()
        .find(|effort| raw.eq_ignore_ascii_case(effort.as_str()))
        .ok_or_else(|| {
            crate::LlmError::invalid_request(format!("unknown reasoning effort `{raw}`"))
        })
    }
}

/// What Anthropic does with a thinking block that fails the prefix check: something before it
/// (the system prompt, the tools or an earlier message) changed after the model produced it.
/// Serialized in snake_case.
///
/// Only models with preserved thinking run the check (see
/// [`ModelCapabilities::preserved_thinking`](crate::ModelCapabilities::preserved_thinking)).
/// Without this setting, what happens depends on the model: a 400 error, which surfaces as
/// [`LlmError::ThinkingBindingMismatch`](crate::LlmError::ThinkingBindingMismatch), or no error
/// and the block reaches the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PrefixMismatchBehavior {
    /// Reject the request, naming the first invalid block.
    Error,
    /// Drop the invalid blocks and answer without them. Dropped reasoning costs output tokens
    /// and the prompt cache from the first dropped block on; the response lists the blocks in
    /// [`ResponseMeta::input_transformations`](crate::ResponseMeta::input_transformations).
    DropBlock,
}

impl PrefixMismatchBehavior {
    /// The wire name: `error` or `drop_block`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::DropBlock => "drop_block",
        }
    }
}

/// Reasoning ("thinking") controls for a chat request. `None` fields keep the provider's
/// default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReasoningConfig {
    /// How hard the model should think.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    /// Token budget for reasoning, for providers that take one (Anthropic manual thinking,
    /// Gemini 2.5 `thinkingBudget`). Adapters may clamp it to the provider's limits and note
    /// that in the response warnings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    /// Whether to return reasoning text or summaries (Gemini `includeThoughts`; on OpenAI
    /// Responses `false` turns off reasoning summaries, which are on by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_thoughts: Option<bool>,
    /// What Anthropic does with a thinking block that fails the prefix check (`thinking.
    /// block_binding.prefix_mismatch_behavior`). `None` leaves it to the model. Anthropic
    /// Messages and Bedrock Converse send it with the beta it needs; it needs thinking on, and
    /// a request that turns thinking off with it set fails before it is sent. Other providers
    /// ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_mismatch_behavior: Option<PrefixMismatchBehavior>,
}

impl ReasoningConfig {
    /// Sets [`effort`](Self::effort).
    #[must_use]
    pub fn with_effort(mut self, effort: ReasoningEffort) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Sets [`budget_tokens`](Self::budget_tokens).
    #[must_use]
    pub fn with_budget_tokens(mut self, budget_tokens: u32) -> Self {
        self.budget_tokens = Some(budget_tokens);
        self
    }

    /// Sets [`include_thoughts`](Self::include_thoughts).
    #[must_use]
    pub fn with_include_thoughts(mut self, include_thoughts: bool) -> Self {
        self.include_thoughts = Some(include_thoughts);
        self
    }

    /// Sets [`prefix_mismatch_behavior`](Self::prefix_mismatch_behavior).
    #[must_use]
    pub fn with_prefix_mismatch_behavior(mut self, behavior: PrefixMismatchBehavior) -> Self {
        self.prefix_mismatch_behavior = Some(behavior);
        self
    }
}

/// A request for token log probabilities in the response.
#[derive(Debug, Clone, Default, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LogProbRequest {
    /// How many alternative tokens to return at each position, besides the chosen one.
    pub top_logprobs: u8,
}

/// A function the model may call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolDefinition {
    /// The name the model calls the tool by.
    pub name: String,
    /// What the tool does and when to use it, for the model to read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for the tool's arguments.
    pub parameters: Value,
    /// Ask the provider to guarantee arguments that match `parameters` (OpenAI and Anthropic
    /// `strict`). Defaults to `false`.
    #[serde(default)]
    pub strict: bool,
    /// Cache breakpoint after this tool's definition, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    /// Keep the tool out of the model's context until a message or a tool search result
    /// refers to it (Anthropic `defer_loading`). Offer it later with a
    /// [`ContentBlock::ToolAddition`](crate::ContentBlock::ToolAddition) that names it. A
    /// deferred tool can be added, changed or removed without invalidating the thinking
    /// already in the conversation (see
    /// [`ModelCapabilities::preserved_thinking`](crate::ModelCapabilities::preserved_thinking)).
    /// Declare at least one tool that is not deferred. Protocols other than Anthropic Messages
    /// send the tool as an ordinary one and note it in the response's warnings. Defaults to
    /// `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub defer_loading: bool,
}

impl ToolDefinition {
    /// A tool named `name` whose arguments follow the JSON Schema `parameters`.
    pub fn new(name: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: None,
            parameters,
            strict: false,
            cache_control: None,
            defer_loading: false,
        }
    }

    /// Sets the description the model reads to decide when to call the tool.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Sets [`strict`](Self::strict).
    #[must_use]
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Sets [`cache_control`](Self::cache_control).
    #[must_use]
    pub fn with_cache_control(mut self, cache_control: CacheControl) -> Self {
        self.cache_control = Some(cache_control);
        self
    }

    /// Sets [`defer_loading`](Self::defer_loading).
    #[must_use]
    pub fn with_defer_loading(mut self, defer_loading: bool) -> Self {
        self.defer_loading = defer_loading;
        self
    }
}

/// Whether and which tool the model must call. Serialized as an object tagged by `type` in
/// snake_case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// The model must not call a tool.
    None,
    /// The model must call at least one tool.
    Required,
    /// The model must call this tool.
    Named {
        /// The tool's [`ToolDefinition::name`].
        name: String,
    },
}

/// How long and detailed the model's answer should be (OpenAI `text.verbosity`). Serialized in
/// snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Verbosity {
    /// Short, to-the-point answers.
    Low,
    /// The model's default level of detail.
    Medium,
    /// Long, thorough answers.
    High,
}

impl Verbosity {
    /// The wire name: `low`, `medium` or `high`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// A tool that runs on the provider's servers rather than in the application: the model calls
/// it and the provider returns the result in the same response, usually for a per-call fee
/// (see [`ModelPricing::tool_call_micros`](crate::ModelPricing::tool_call_micros)).
///
/// Adapters map each variant to the provider's own tool (Anthropic `web_search_*`, OpenAI
/// Responses `web_search`, Gemini `google_search`, ...). A provider without the tool fails the
/// call under [`DegradationPolicy::Strict`] and drops it with a warning otherwise. Serialized
/// as an object tagged by `type` in snake_case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum BuiltinTool {
    /// Web search (Anthropic `web_search`, OpenAI `web_search`, Gemini Google Search
    /// grounding).
    WebSearch {
        /// Most searches the model may run in this call.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_uses: Option<u32>,
        /// Only search these domains; empty allows all.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        allowed_domains: Vec<String>,
        /// Never search these domains.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        blocked_domains: Vec<String>,
        /// Approximate user location to localize results, in the provider's shape (for
        /// example `{"type": "approximate", "city": "...", "country": "US"}`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        user_location: Option<Value>,
    },
    /// Fetching the content of a URL (Anthropic `web_fetch`).
    WebFetch {
        /// Most fetches the model may run in this call.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_uses: Option<u32>,
        /// Only fetch from these domains; empty allows all.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        allowed_domains: Vec<String>,
        /// Never fetch from these domains.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        blocked_domains: Vec<String>,
    },
    /// A sandboxed code interpreter (Anthropic `code_execution`, OpenAI `code_interpreter`,
    /// Gemini `code_execution`).
    CodeExecution {},
    /// Search over files uploaded to the provider (OpenAI `file_search`).
    FileSearch {
        /// The vector stores to search.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        vector_store_ids: Vec<String>,
        /// Most results to return per search.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_num_results: Option<u32>,
    },
    /// Reading URLs given in the prompt (Gemini `url_context`).
    UrlContext {},
    /// A provider tool the IR does not model, passed through verbatim.
    Provider {
        /// The wire protocol the tool is for, named as in
        /// [`OpaqueToken::protocol`](crate::OpaqueToken::protocol) (`anthropic`,
        /// `open_responses`, `gemini`, `bedrock`). Other adapters treat the tool as
        /// unsupported.
        provider: String,
        /// The provider's tool object, sent as is.
        spec: Value,
    },
}

impl BuiltinTool {
    /// The tool's name in snake_case (`web_search`, `web_fetch`, `code_execution`,
    /// `file_search`, `url_context` or `provider`), as used in warnings and in
    /// [`Usage::server_tool_calls`](crate::Usage::server_tool_calls).
    pub fn name(&self) -> &'static str {
        match self {
            Self::WebSearch { .. } => "web_search",
            Self::WebFetch { .. } => "web_fetch",
            Self::CodeExecution {} => "code_execution",
            Self::FileSearch { .. } => "file_search",
            Self::UrlContext {} => "url_context",
            Self::Provider { .. } => "provider",
        }
    }

    /// Web search with no limits.
    pub fn web_search() -> Self {
        Self::WebSearch {
            max_uses: None,
            allowed_domains: Vec::new(),
            blocked_domains: Vec::new(),
            user_location: None,
        }
    }
}

/// Portable remote/ephemeral MCP server configuration translated natively per provider:
/// - LM Studio `/api/v1/chat`: `integrations[].type = "ephemeral_mcp"`
/// - OpenAI Responses `/v1/responses`: `tools[].type = "mcp"`
/// - Anthropic Messages `/v1/messages`: `mcp_servers[].type = "url"` (+ `mcp-client-2025-11-20` beta)
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
///
/// `Debug` redacts header values and the authorization token. Serialization does not: the
/// JSON form carries them in plain text.
pub struct McpServerConfig {
    /// Name that identifies this server to the provider and the model.
    pub server_label: String,
    /// The server's URL. The provider connects to it, not ConnectLLM.
    pub server_url: String,
    /// Tools the model may use from this server; empty allows all of them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Extra HTTP headers the provider sends to the server, where the provider supports
    /// custom headers. Values may be secrets.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Bearer token the provider presents to the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_token: Option<String>,
    /// OpenAI Responses `require_approval` mode, such as `"never"` or `"always"`. Other
    /// providers ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_approval: Option<String>,
}

impl std::fmt::Debug for McpServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct RedactedHeaders<'a>(&'a BTreeMap<String, String>);
        impl std::fmt::Debug for RedactedHeaders<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let mut m = f.debug_map();
                for k in self.0.keys() {
                    m.entry(k, &"[REDACTED]");
                }
                m.finish()
            }
        }
        f.debug_struct("McpServerConfig")
            .field("server_label", &self.server_label)
            .field("server_url", &self.server_url)
            .field("allowed_tools", &self.allowed_tools)
            .field("headers", &RedactedHeaders(&self.headers))
            .field(
                "authorization_token",
                &self.authorization_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("require_approval", &self.require_approval)
            .finish()
    }
}

impl McpServerConfig {
    /// A server labelled `server_label` at `server_url`, with every tool allowed and no
    /// credentials.
    pub fn new(server_label: impl Into<String>, server_url: impl Into<String>) -> Self {
        Self {
            server_label: server_label.into(),
            server_url: server_url.into(),
            allowed_tools: Vec::new(),
            headers: BTreeMap::new(),
            authorization_token: None,
            require_approval: None,
        }
    }

    /// Limits the model to the named tools.
    pub fn with_allowed_tools<I, S>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_tools = tools.into_iter().map(Into::into).collect();
        self
    }

    /// Adds an HTTP header for the provider to send to the server.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Sets the bearer token the provider presents to the server.
    pub fn with_authorization_token(mut self, token: impl Into<String>) -> Self {
        self.authorization_token = Some(token.into());
        self
    }

    /// Sets the OpenAI Responses approval mode.
    pub fn with_require_approval(mut self, mode: impl Into<String>) -> Self {
        self.require_approval = Some(mode.into());
        self
    }
}

/// When a [`ContextEdit`] starts to apply. Serialized as `{"type": ..., "value": n}` with the
/// type in snake_case, the same shape as the Anthropic wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContextTrigger {
    /// Once the prompt reaches this many input tokens.
    InputTokens(u32),
    /// Once the conversation holds this many tool uses.
    ToolUses(u32),
}

/// How many recent assistant turns keep their thinking under
/// [`ContextEdit::ClearThinking`]. Serialized in snake_case: `{"turns": n}` or `"all"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ThinkingKeep {
    /// The thinking of the last `n` assistant turns (at least 1), counting the turn in
    /// progress.
    Turns(u32),
    /// Every thinking block, which keeps the prompt cache intact.
    All,
}

/// A server-side edit the provider applies to the conversation before the model reads it, so
/// a long-running agent stays inside the context window. The application keeps and resends
/// its full history; the provider does the editing.
///
/// Anthropic Messages maps each variant to a `context_management.edits` entry and adds the
/// beta flag it needs. Other adapters have no equivalent: they fail the call under
/// [`DegradationPolicy::Strict`] and drop the edit with a warning otherwise. (OpenAI
/// Responses compaction is set with [`ChatRequest::compact_threshold`].) Serialized as an
/// object tagged by `type` in snake_case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContextEdit {
    /// Summarize the earlier conversation once the prompt reaches a threshold (Anthropic
    /// `compact_20260112`). The response then starts with a compaction block, which must stay
    /// in the history: the provider drops everything before it on the next request.
    Compact {
        /// Input tokens that trigger the summary; the provider's default (150,000 on
        /// Anthropic) when `None`. Anthropic requires at least 50,000.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        trigger_input_tokens: Option<u32>,
        /// A summarization prompt that replaces the provider's default one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<String>,
        /// Stop right after the summary ([`FinishReason::Compaction`](crate::FinishReason::Compaction))
        /// so the application can add messages before the model continues.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        pause_after_compaction: bool,
    },
    /// Replace the oldest tool results with a placeholder once the prompt grows (Anthropic
    /// `clear_tool_uses_20250919`).
    ClearToolUses {
        /// When clearing starts; the provider's default (100,000 input tokens on Anthropic)
        /// when `None`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        trigger: Option<ContextTrigger>,
        /// How many recent tool uses to keep (Anthropic's default is 3).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keep_tool_uses: Option<u32>,
        /// Clear only when at least this many input tokens can go, so a prompt-cache break is
        /// worth it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clear_at_least_input_tokens: Option<u32>,
        /// Tools whose uses and results are never cleared.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        exclude_tools: Vec<String>,
        /// Also clear the tool calls' inputs, not only their results.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        clear_tool_inputs: bool,
    },
    /// Remove thinking blocks from earlier assistant turns (Anthropic
    /// `clear_thinking_20251015`). Anthropic applies it before any other edit.
    ClearThinking {
        /// Which turns keep their thinking; one turn when `None`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keep: Option<ThinkingKeep>,
    },
    /// A provider edit the IR does not model, sent verbatim in the provider's edit list.
    Provider {
        /// The wire protocol it is for, named as in
        /// [`OpaqueToken::protocol`](crate::OpaqueToken::protocol) (`anthropic`).
        provider: String,
        /// The edit object, sent as is.
        spec: Value,
    },
}

impl ContextEdit {
    /// Compaction at the provider's default threshold, with its default prompt.
    pub fn compact() -> Self {
        Self::Compact {
            trigger_input_tokens: None,
            instructions: None,
            pause_after_compaction: false,
        }
    }

    /// Tool-result clearing with the provider's defaults.
    pub fn clear_tool_uses() -> Self {
        Self::ClearToolUses {
            trigger: None,
            keep_tool_uses: None,
            clear_at_least_input_tokens: None,
            exclude_tools: Vec::new(),
            clear_tool_inputs: false,
        }
    }

    /// Thinking clearing that keeps the thinking `keep` names.
    pub fn clear_thinking(keep: ThinkingKeep) -> Self {
        Self::ClearThinking { keep: Some(keep) }
    }

    /// The edit's name in snake_case (`compact`, `clear_tool_uses`, `clear_thinking` or
    /// `provider`), as used in warnings.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Compact { .. } => "compact",
            Self::ClearToolUses { .. } => "clear_tool_uses",
            Self::ClearThinking { .. } => "clear_thinking",
            Self::Provider { .. } => "provider",
        }
    }
}

/// A request for a summary of the conversation in place of a reply (Anthropic on-demand
/// compaction, `compaction: {"type": "summarize"}`).
///
/// The response holds one compaction block and finishes with
/// [`FinishReason::Compaction`](crate::FinishReason::Compaction). Put that message first in
/// the history in place of the messages it summarizes, and keep it exactly as returned. When
/// no summary comes back the response is empty and its finish reason says why. Adapters for
/// providers without on-demand compaction fail the call whatever the degradation policy,
/// since answering instead would not be what was asked.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompactionRequest {
    /// A summarization prompt that replaces the provider's default one (at most 16,384
    /// characters on Anthropic).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

impl CompactionRequest {
    /// A summary with the provider's default prompt.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`instructions`](Self::instructions).
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }
}

/// One model of a [`RefusalFallbacks::Models`] chain, with settings for its attempt only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FallbackModel {
    /// The model to try.
    pub model: String,
    /// `max_output_tokens` for this attempt; the request's when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Reasoning for this attempt, mapped with this model's rules; the request's when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    /// Speed mode for this attempt, such as `"fast"`; the request's when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
}

impl FallbackModel {
    /// A fallback to `model` with the request's settings.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            max_output_tokens: None,
            reasoning: None,
            speed: None,
        }
    }

    /// Sets [`max_output_tokens`](Self::max_output_tokens).
    #[must_use]
    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Sets [`reasoning`](Self::reasoning).
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: ReasoningConfig) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Sets [`speed`](Self::speed).
    #[must_use]
    pub fn with_speed(mut self, speed: impl Into<String>) -> Self {
        self.speed = Some(speed.into());
        self
    }
}

/// Models the provider retries on, inside the same call, when the requested model declines
/// for policy reasons (Anthropic server-side `fallbacks`). Only a safety decline triggers
/// them: rate limits, overloads and server errors come back as they are. Serialized in
/// snake_case: `"default"` or `{"models": [...]}`.
///
/// [`ResponseMeta::resolved_model`](crate::ResponseMeta::resolved_model) names the model that
/// answered and [`ResponseMeta::served_by_fallback`](crate::ResponseMeta::served_by_fallback)
/// says whether it was a fallback; [`Usage::iterations`](crate::Usage::iterations) records
/// each model's attempt, and costs are priced per model. Adapters for providers without
/// server-side fallback fail the call under [`DegradationPolicy::Strict`] and drop the
/// setting with a warning otherwise.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RefusalFallbacks {
    /// The provider's recommended fallback for the refusal's category.
    Default,
    /// These models, tried in order (Anthropic takes up to three).
    Models(Vec<FallbackModel>),
}

/// A provider-neutral chat request: the conversation, tools and generation settings.
///
/// Adapters translate it to each provider's wire format. Optional settings left at `None` or
/// empty keep the provider's default and are omitted from JSON. Build one with
/// [`new`](Self::new) and the `with_*` methods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ChatRequest {
    /// Logical model id (e.g. "claude-sonnet-4-6") or virtual route ("route:fastest").
    pub model: String,
    /// The conversation so far, oldest first.
    pub messages: Vec<Message>,
    /// Tools the model may call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    /// Whether and which tool the model must call; `None` lets the provider decide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Required output shape; `None` for free text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// Most tokens the response may contain, reasoning included where the provider counts it.
    /// Anthropic requires a value, so its adapter supplies one when this is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Sampling temperature. Claude rejects a value other than 1 while thinking is on, so the
    /// adapters drop it there with a warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff, between 0 and 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Strings that end generation when the model produces one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// Reasoning controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    /// Ask for token log probabilities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogProbRequest>,
    /// Optional Open Responses stateful chaining id; bypassed if endpoint is stateless.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Optional session/prefix hash for KV-cache-sticky routing. Also sent as OpenAI's
    /// `prompt_cache_key`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_affinity_key: Option<String>,
    /// Optional prompt cache retention policy (e.g. `"in_memory"`, `"5m"`, `"1h"`, `"24h"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<String>,
    /// Optional server-side context compaction token threshold (e.g. OpenAI Responses `context_management`).
    /// Anthropic compaction is set with [`context_edits`](Self::context_edits) instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_threshold: Option<u32>,
    /// Server-side edits that keep a long conversation inside the context window: compaction,
    /// clearing old tool results or thinking (Anthropic `context_management`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_edits: Vec<ContextEdit>,
    /// Ask for a summary of the conversation instead of a reply (Anthropic on-demand
    /// compaction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<CompactionRequest>,
    /// Models the provider retries on when the requested model declines for policy reasons
    /// (Anthropic server-side `fallbacks`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_fallbacks: Option<RefusalFallbacks>,
    /// Optional provider execution/service tier (e.g. `"auto"`, `"flex"`, `"priority"`, `"ON_DEMAND"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Output speed mode, such as `"fast"` (Anthropic fast mode), which providers bill at a
    /// premium. `None` keeps the provider's standard speed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
    /// Where the provider should run inference, such as `"us"` (Anthropic `inference_geo`),
    /// which providers may bill at a premium. `None` keeps the provider's or workspace's
    /// default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    /// How long and detailed the answer should be (OpenAI `text.verbosity`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<Verbosity>,
    /// Whether the provider may store the request and response for later retrieval (OpenAI
    /// and Gemini `store`). `None` keeps the provider's default, which for some providers is
    /// to store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Whether the model may call several tools in one turn (`parallel_tool_calls`; Anthropic
    /// `disable_parallel_tool_use` inverted). `None` keeps the provider's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// A stable, privacy-preserving id for the end user (OpenAI `safety_identifier`), which
    /// providers use to attribute abuse. Hash user ids rather than sending them raw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    /// Provider-hosted tools the model may use, such as web search or code execution.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub builtin_tools: Vec<BuiltinTool>,
    /// Portable remote/ephemeral MCP servers exposed to supporting runtimes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<McpServerConfig>,
    /// Provider-specific fields merged into the top level of the request body last, so they
    /// can supply options the IR does not model. Routing and accounting fields are reserved.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_params: BTreeMap<String, Value>,
    /// Beta flags to send for this request only, such as `"files-api-2025-04-14"`: the
    /// `anthropic-beta` flags of the Anthropic Messages API. The adapter adds them to the ones
    /// it derives from the request and to any configured on it (each sent once, in order), so a
    /// proxy can forward a client's flags and one conversation can turn a beta on. Anthropic
    /// Messages sends them in the `anthropic-beta` header, Bedrock InvokeModel in the body's
    /// `anthropic_beta` and Bedrock Converse in `additionalModelRequestFields`. Other protocols
    /// leave them out with a warning, or fail the request under `Strict`. An entry may be a
    /// comma-separated list. Omitted from JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provider_betas: Vec<String>,
    /// Run the request as a background response (OpenAI Responses `background: true`), with
    /// these options. Only `Client::submit_background` and `submit_background_stream` send
    /// such a request; `chat` and `chat_stream` refuse it, since they wait for the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<BackgroundOptions>,
}

/// How soon a background response must finish (OpenAI Responses
/// `background_options.completion_window`). The longer windows are billed at a discount.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CompletionWindow {
    /// As soon as possible, at the standard price. The provider's default.
    #[default]
    #[serde(rename = "soonest")]
    Soonest,
    /// Within two hours.
    #[serde(rename = "2h")]
    TwoHours,
    /// Within eight hours.
    #[serde(rename = "8h")]
    EightHours,
}

impl CompletionWindow {
    /// The wire name: `soonest`, `2h` or `8h`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Soonest => "soonest",
            Self::TwoHours => "2h",
            Self::EightHours => "8h",
        }
    }
}

/// Options for a background response. See [`ChatRequest::background`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackgroundOptions {
    /// How soon the response must finish. `None` keeps the provider's default (`soonest`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_window: Option<CompletionWindow>,
    /// Groups the requests of one task (OpenAI `background_options.continuation_id`), so
    /// follow-ups that reuse the model, service tier and window keep their cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation_id: Option<String>,
}

impl BackgroundOptions {
    /// Options with every field unset: the provider's default window.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`completion_window`](Self::completion_window).
    pub fn with_completion_window(mut self, window: CompletionWindow) -> Self {
        self.completion_window = Some(window);
        self
    }

    /// Sets [`continuation_id`](Self::continuation_id).
    pub fn with_continuation_id(mut self, id: impl Into<String>) -> Self {
        self.continuation_id = Some(id.into());
        self
    }

    /// The window the response runs in: the one set, else `soonest`.
    pub fn window(&self) -> CompletionWindow {
        self.completion_window.unwrap_or_default()
    }
}

/// An in-place system message the Anthropic API would reject for where it sits. See
/// [`ChatRequest::misplaced_system_messages`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MisplacedSystemMessage {
    /// Index of the message in [`ChatRequest::messages`].
    pub index: usize,
    /// What is wrong with its position.
    pub reason: String,
}

impl ChatRequest {
    /// The in-place system messages (see [`Message::is_in_place_system`]) that sit where the
    /// Anthropic API answers 400: it accepts one only right after a user turn (a user message,
    /// tool results included, or an assistant turn that ends in a server tool result), and
    /// only at the end of the conversation or right before an assistant turn. A run of
    /// consecutive ones is checked together. Messages that join the system prompt are not
    /// part of the sequence, and a message with no content is left out. Check before sending
    /// a conversation with such messages; Anthropic Messages and Bedrock InvokeModel fail the
    /// call with [`LlmError::InvalidRequest`](crate::LlmError::InvalidRequest) naming the
    /// message otherwise.
    pub fn misplaced_system_messages(&self) -> Vec<MisplacedSystemMessage> {
        // The messages that exist on the wire: not the ones that join the system prompt.
        let wire: Vec<(usize, &Message)> = self
            .messages
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                !matches!(m.role, Role::System | Role::Developer) || m.is_in_place_system()
            })
            .filter(|(_, m)| !(m.is_in_place_system() && m.content.is_empty()))
            .collect();
        let mut out = Vec::new();
        let mut at = 0;
        while at < wire.len() {
            if !wire[at].1.is_in_place_system() {
                at += 1;
                continue;
            }
            let end = (at..wire.len())
                .find(|&i| !wire[i].1.is_in_place_system())
                .unwrap_or(wire.len());
            let after_user_turn = match at.checked_sub(1).map(|i| wire[i].1) {
                Some(prev) => match prev.role {
                    Role::User | Role::Tool => true,
                    Role::Assistant => matches!(
                        prev.content.last(),
                        Some(ContentBlock::Opaque { item, .. })
                            if item
                                .get("type")
                                .and_then(Value::as_str)
                                .is_some_and(|t| t.ends_with("_tool_result"))
                    ),
                    _ => false,
                },
                None => false,
            };
            let before_assistant_or_end = wire
                .get(end)
                .is_none_or(|(_, next)| next.role == Role::Assistant);
            let reason = if !after_user_turn {
                Some("an in-place system message must come right after a user turn")
            } else if !before_assistant_or_end {
                Some(
                    "an in-place system message must end the conversation or come right before an assistant turn",
                )
            } else {
                None
            };
            if let Some(reason) = reason {
                for (index, _) in &wire[at..end] {
                    out.push(MisplacedSystemMessage {
                        index: *index,
                        reason: reason.to_string(),
                    });
                }
            }
            at = end;
        }
        out
    }

    /// A request for `model` with `messages` and every option unset.
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
            tools: Vec::new(),
            tool_choice: None,
            response_format: None,
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            stop_sequences: Vec::new(),
            reasoning: None,
            logprobs: None,
            previous_response_id: None,
            cache_affinity_key: None,
            prompt_cache_retention: None,
            compact_threshold: None,
            context_edits: Vec::new(),
            compaction: None,
            refusal_fallbacks: None,
            service_tier: None,
            speed: None,
            inference_geo: None,
            verbosity: None,
            store: None,
            parallel_tool_calls: None,
            safety_identifier: None,
            builtin_tools: Vec::new(),
            mcp_servers: Vec::new(),
            extra_params: BTreeMap::new(),
            provider_betas: Vec::new(),
            background: None,
        }
    }

    /// Sets [`background`](Self::background).
    pub fn with_background(mut self, options: BackgroundOptions) -> Self {
        self.background = Some(options);
        self
    }

    /// Sets the system prompt: replaces the first message if it is a system message,
    /// otherwise inserts one at the start.
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        let sys = Message::system(system);
        if matches!(self.messages.first().map(|m| m.role), Some(Role::System)) {
            self.messages[0] = sys;
        } else {
            self.messages.insert(0, sys);
        }
        self
    }

    /// Replaces [`tools`](Self::tools).
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Sets [`tool_choice`](Self::tool_choice).
    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    /// Sets [`response_format`](Self::response_format).
    pub fn with_response_format(mut self, response_format: ResponseFormat) -> Self {
        self.response_format = Some(response_format);
        self
    }

    /// Sets [`max_output_tokens`](Self::max_output_tokens).
    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Sets [`temperature`](Self::temperature).
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets [`top_p`](Self::top_p).
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Replaces [`stop_sequences`](Self::stop_sequences).
    pub fn with_stop_sequences(mut self, stop_sequences: Vec<String>) -> Self {
        self.stop_sequences = stop_sequences;
        self
    }

    /// Sets [`reasoning`](Self::reasoning).
    pub fn with_reasoning(mut self, reasoning: ReasoningConfig) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Asks for log probabilities with `top_logprobs` alternatives per token.
    pub fn with_logprobs(mut self, top_logprobs: u8) -> Self {
        self.logprobs = Some(LogProbRequest { top_logprobs });
        self
    }

    /// Sets [`previous_response_id`](Self::previous_response_id).
    pub fn with_previous_response_id(mut self, id: impl Into<String>) -> Self {
        self.previous_response_id = Some(id.into());
        self
    }

    /// Sets [`cache_affinity_key`](Self::cache_affinity_key).
    pub fn with_cache_affinity(mut self, key: impl Into<String>) -> Self {
        self.cache_affinity_key = Some(key.into());
        self
    }

    /// Sets [`prompt_cache_retention`](Self::prompt_cache_retention).
    pub fn with_prompt_cache_retention(mut self, retention: impl Into<String>) -> Self {
        self.prompt_cache_retention = Some(retention.into());
        self
    }

    /// Sets [`compact_threshold`](Self::compact_threshold).
    pub fn with_compact_threshold(mut self, threshold: u32) -> Self {
        self.compact_threshold = Some(threshold);
        self
    }

    /// Adds one edit to [`context_edits`](Self::context_edits).
    pub fn with_context_edit(mut self, edit: ContextEdit) -> Self {
        self.context_edits.push(edit);
        self
    }

    /// Sets [`compaction`](Self::compaction), making this a request for a summary.
    pub fn with_compaction(mut self, compaction: CompactionRequest) -> Self {
        self.compaction = Some(compaction);
        self
    }

    /// Sets [`refusal_fallbacks`](Self::refusal_fallbacks).
    pub fn with_refusal_fallbacks(mut self, fallbacks: RefusalFallbacks) -> Self {
        self.refusal_fallbacks = Some(fallbacks);
        self
    }

    /// The models [`refusal_fallbacks`](Self::refusal_fallbacks) names to serve this request
    /// after a refusal, in order. Empty for none or for the provider's default.
    pub fn fallback_models(&self) -> impl Iterator<Item = &str> {
        match &self.refusal_fallbacks {
            Some(RefusalFallbacks::Models(models)) => models.as_slice(),
            _ => &[],
        }
        .iter()
        .map(|f| f.model.as_str())
    }

    /// The most times one call with this request may run a model, for bounding its cost: once,
    /// plus a summary pass for a threshold compaction edit, plus one per refusal fallback (one
    /// for the provider's default).
    pub fn max_model_runs(&self) -> u64 {
        let compaction = self.compaction.is_none()
            && self.context_edits.iter().any(|edit| match edit {
                ContextEdit::Compact { .. } => true,
                ContextEdit::Provider { spec, .. } => spec
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.starts_with("compact")),
                _ => false,
            });
        let fallbacks = match &self.refusal_fallbacks {
            None => 0,
            Some(RefusalFallbacks::Models(models)) => models.len() as u64,
            Some(_) => 1,
        };
        1 + u64::from(compaction) + fallbacks
    }

    /// Sets [`service_tier`](Self::service_tier).
    pub fn with_service_tier(mut self, tier: impl Into<String>) -> Self {
        self.service_tier = Some(tier.into());
        self
    }

    /// Sets [`speed`](Self::speed).
    pub fn with_speed(mut self, speed: impl Into<String>) -> Self {
        self.speed = Some(speed.into());
        self
    }

    /// Adds `betas` to [`provider_betas`](Self::provider_betas).
    #[must_use]
    pub fn with_provider_betas<I, S>(mut self, betas: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.provider_betas
            .extend(betas.into_iter().map(Into::into));
        self
    }

    /// Sets [`inference_geo`](Self::inference_geo).
    pub fn with_inference_geo(mut self, geo: impl Into<String>) -> Self {
        self.inference_geo = Some(geo.into());
        self
    }

    /// Sets [`verbosity`](Self::verbosity).
    pub fn with_verbosity(mut self, verbosity: Verbosity) -> Self {
        self.verbosity = Some(verbosity);
        self
    }

    /// Sets [`store`](Self::store).
    pub fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    /// Sets [`parallel_tool_calls`](Self::parallel_tool_calls).
    pub fn with_parallel_tool_calls(mut self, parallel: bool) -> Self {
        self.parallel_tool_calls = Some(parallel);
        self
    }

    /// Sets [`safety_identifier`](Self::safety_identifier).
    pub fn with_safety_identifier(mut self, id: impl Into<String>) -> Self {
        self.safety_identifier = Some(id.into());
        self
    }

    /// Adds one provider-hosted tool to [`builtin_tools`](Self::builtin_tools).
    pub fn with_builtin_tool(mut self, tool: BuiltinTool) -> Self {
        self.builtin_tools.push(tool);
        self
    }

    /// Replaces [`builtin_tools`](Self::builtin_tools).
    pub fn with_builtin_tools(mut self, tools: Vec<BuiltinTool>) -> Self {
        self.builtin_tools = tools;
        self
    }

    /// Adds one MCP server to [`mcp_servers`](Self::mcp_servers).
    pub fn with_mcp_server(mut self, server: McpServerConfig) -> Self {
        self.mcp_servers.push(server);
        self
    }

    /// Replaces [`mcp_servers`](Self::mcp_servers).
    pub fn with_mcp_servers(mut self, servers: Vec<McpServerConfig>) -> Self {
        self.mcp_servers = servers;
        self
    }
}

/// What embeddings will be used for, for providers that tune them by task (Gemini and Vertex
/// `task_type`, Cohere on Bedrock `input_type`). Serialized in snake_case.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EmbeddingTask {
    /// A search query, to be matched against documents.
    RetrievalQuery,
    /// A document, to be found by queries.
    RetrievalDocument,
    /// Comparing texts with each other.
    SemanticSimilarity,
    /// Input to a classifier.
    Classification,
    /// Input to clustering.
    Clustering,
    /// No task given; the provider's default.
    #[default]
    Unspecified,
}

/// A request to embed texts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EmbeddingRequest {
    /// The embedding model id.
    pub model: String,
    /// Texts to embed; the response has one vector per input, in this order.
    pub inputs: Vec<String>,
    /// What the embeddings are for. Defaults to [`EmbeddingTask::Unspecified`].
    #[serde(default)]
    pub task: EmbeddingTask,
    /// Output vector length, for models that can shorten their embeddings; `None` for the
    /// model's native size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
}

impl EmbeddingRequest {
    /// A request to embed `inputs` with `model`, with no task and native dimensions.
    pub fn new(model: impl Into<String>, inputs: Vec<String>) -> Self {
        Self {
            model: model.into(),
            inputs,
            task: EmbeddingTask::Unspecified,
            dimensions: None,
        }
    }

    /// Sets [`task`](Self::task).
    pub fn with_task(mut self, task: EmbeddingTask) -> Self {
        self.task = task;
        self
    }

    /// Sets [`dimensions`](Self::dimensions).
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }
}

/// The vectors for an [`EmbeddingRequest`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EmbeddingResponse {
    /// One vector per input, in input order.
    pub embeddings: Vec<Vec<f32>>,
    /// Length of each vector.
    pub dimensions: u32,
    /// Tokens consumed, in `input_tokens`.
    pub usage: Usage,
    /// Which endpoint and model served the call, and how.
    pub meta: ResponseMeta,
}

/// A request to rank documents by relevance to a query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankRequest {
    /// The rerank model id.
    pub model: String,
    /// The query to rank against.
    pub query: String,
    /// Documents to rank. Results refer to them by index.
    pub documents: Vec<String>,
    /// Return only the best `top_n` results; `None` returns all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n: Option<usize>,
}

impl RerankRequest {
    /// A request to rank `documents` by relevance to `query`.
    pub fn new(model: impl Into<String>, query: impl Into<String>, documents: Vec<String>) -> Self {
        Self {
            model: model.into(),
            query: query.into(),
            documents,
            top_n: None,
        }
    }

    /// Sets [`top_n`](Self::top_n).
    #[must_use]
    pub fn with_top_n(mut self, top_n: usize) -> Self {
        self.top_n = Some(top_n);
        self
    }
}

/// One ranked document in a [`RerankResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResult {
    /// Position of the document in [`RerankRequest::documents`].
    pub index: usize,
    /// The provider's relevance score; higher is more relevant. Scales differ between
    /// providers.
    pub relevance_score: f32,
}

/// The ranking for a [`RerankRequest`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankResponse {
    /// Ranked documents, in the order the provider returned them (usually best first).
    pub results: Vec<RerankResult>,
    /// Input tokens consumed, when the provider reports them.
    pub usage: Usage,
    /// Which endpoint and model served the call, and how.
    pub meta: ResponseMeta,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchItem {
    pub custom_id: String,
    pub request: ChatRequest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum BatchInput {
    Inline {
        items: Vec<BatchItem>,
    },
    JsonlPath {
        path: PathBuf,
    },
    ExternalUri {
        input_uri: String,
        output_uri: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BatchSubmitRequest {
    pub model: String,
    pub input: BatchInput,
    pub idempotency_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_window_hours: Option<u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

impl BatchSubmitRequest {
    /// A batch for one model. Namespace the key by tenant. Only the local spool guarantees
    /// deduplication. Some remote services use it as a display name. Reconcile uncertain
    /// submissions before resending.
    pub fn new(
        model: impl Into<String>,
        input: BatchInput,
        idempotency_key: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            input,
            idempotency_key: idempotency_key.into(),
            completion_window_hours: None,
            metadata: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BatchState {
    Validating,
    InProgress,
    Finalizing,
    Completed,
    Failed,
    Cancelling,
    Cancelled,
    Expired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BatchJob {
    pub id: String,
    pub endpoint: String,
    pub state: BatchState,
    pub total: u64,
    pub completed: u64,
    pub failed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_uri: Option<String>,
    /// Separate provider file of failed rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_uri: Option<String>,
    /// Local spool content binding for retry validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_digest: Option<String>,
    /// The spool returned a previous submission. No additional work was dispatched.
    #[serde(skip)]
    pub reused: bool,
}

impl BatchJob {
    /// A job `id` on `endpoint` in `state`, with zero row counts and no output URI.
    pub fn new(id: impl Into<String>, endpoint: impl Into<String>, state: BatchState) -> Self {
        Self {
            id: id.into(),
            endpoint: endpoint.into(),
            state,
            total: 0,
            completed: 0,
            failed: 0,
            output_uri: None,
            error_uri: None,
            input_digest: None,
            reused: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BatchRowOutcome {
    pub custom_id: String,
    pub result: Result<ChatResponse, String>,
    /// How to treat a failed row; `None` for a row that succeeded. The local batch spool
    /// stores it in `results.jsonl` in the [`ErrorDisposition`] JSON form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_disposition: Option<ErrorDisposition>,
}

impl BatchRowOutcome {
    /// A row that produced `response`.
    pub fn success(custom_id: impl Into<String>, response: ChatResponse) -> Self {
        Self {
            custom_id: custom_id.into(),
            result: Ok(response),
            error_disposition: None,
        }
    }

    /// A row that failed with `message`; `disposition` says how a pipeline should treat it.
    pub fn failure(
        custom_id: impl Into<String>,
        message: impl Into<String>,
        disposition: ErrorDisposition,
    ) -> Self {
        Self {
            custom_id: custom_id.into(),
            result: Err(message.into()),
            error_disposition: Some(disposition),
        }
    }
}

/// Where a background response stands (OpenAI Responses `status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BackgroundState {
    /// Accepted and waiting to run.
    Queued,
    /// Running.
    InProgress,
    /// Finished with a complete answer.
    Completed,
    /// Finished early, for example at the output limit; the answer so far is kept.
    Incomplete,
    /// Ended with an error.
    Failed,
    /// Cancelled before it finished.
    Cancelled,
}

impl BackgroundState {
    /// The state for a provider `status`, or `None` for one this version does not know.
    pub fn from_status(status: &str) -> Option<Self> {
        Some(match status {
            "queued" => Self::Queued,
            "in_progress" => Self::InProgress,
            "completed" => Self::Completed,
            "incomplete" => Self::Incomplete,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => return None,
        })
    }

    /// Whether the response has stopped and will not change again.
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Queued | Self::InProgress)
    }
}

/// A background response as last seen: submitted, retrieved or cancelled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackgroundResponse {
    /// The provider's response id, for retrieving, cancelling or resuming it.
    pub id: String,
    /// The endpoint that holds it.
    pub endpoint: String,
    /// The model it runs on.
    pub model: String,
    pub state: BackgroundState,
    /// The window it was submitted with, when the client knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_window: Option<CompletionWindow>,
    /// The answer once the response has stopped (whatever was produced, for a failed or
    /// cancelled one), with its usage and cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<ChatResponse>,
    /// The provider's error message for a failed response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl BackgroundResponse {
    /// Response `id` on `endpoint` for `model`, in `state`, with no answer yet.
    pub fn new(
        id: impl Into<String>,
        endpoint: impl Into<String>,
        model: impl Into<String>,
        state: BackgroundState,
    ) -> Self {
        Self {
            id: id.into(),
            endpoint: endpoint.into(),
            model: model.into(),
            state,
            completion_window: None,
            response: None,
            error: None,
        }
    }
}

/// One event of a background response's stream, with the provider's position for resuming.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackgroundEvent {
    /// The `sequence_number` of the provider event this came from. Resume after the last one
    /// seen with `Client::resume_background_stream`. `None` when the provider gave none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence_number: Option<u64>,
    pub event: crate::StreamEvent,
}

impl BackgroundEvent {
    /// `event`, decoded from the provider event numbered `sequence_number`.
    pub fn new(sequence_number: Option<u64>, event: crate::StreamEvent) -> Self {
        Self {
            sequence_number,
            event,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LocalModelInstance {
    pub id: String,
    pub loaded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<u32>,
    /// The reasoning settings the runtime accepts for this model, in the runtime's own words
    /// (LM Studio: some of `off`, `on`, `low`, `medium`, `high`, `xhigh`). Empty when the
    /// runtime does not say.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_levels: Vec<String>,
    /// The reasoning setting the runtime uses when a request names none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_default: Option<String>,
}

impl LocalModelInstance {
    /// An instance of the model `id` that is not loaded, with nothing else known.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            ..Self::default()
        }
    }

    /// Sets [`loaded`](Self::loaded).
    #[must_use]
    pub fn with_loaded(mut self, loaded: bool) -> Self {
        self.loaded = loaded;
        self
    }

    /// Sets [`quantization`](Self::quantization).
    #[must_use]
    pub fn with_quantization(mut self, quantization: impl Into<String>) -> Self {
        self.quantization = Some(quantization.into());
        self
    }

    /// Sets [`active_context_window`](Self::active_context_window).
    #[must_use]
    pub fn with_active_context_window(mut self, active_context_window: u64) -> Self {
        self.active_context_window = Some(active_context_window);
        self
    }

    /// Sets [`vram_used_bytes`](Self::vram_used_bytes).
    #[must_use]
    pub fn with_vram_used_bytes(mut self, vram_used_bytes: u64) -> Self {
        self.vram_used_bytes = Some(vram_used_bytes);
        self
    }

    /// Sets [`queue_depth`](Self::queue_depth).
    #[must_use]
    pub fn with_queue_depth(mut self, queue_depth: u32) -> Self {
        self.queue_depth = Some(queue_depth);
        self
    }

    /// Sets [`reasoning_levels`](Self::reasoning_levels).
    #[must_use]
    pub fn with_reasoning_levels<I, S>(mut self, levels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.reasoning_levels = levels.into_iter().map(Into::into).collect();
        self
    }

    /// Sets [`reasoning_default`](Self::reasoning_default).
    #[must_use]
    pub fn with_reasoning_default(mut self, level: impl Into<String>) -> Self {
        self.reasoning_default = Some(level.into());
        self
    }
}

/// Normalized model metadata returned by live provider discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DiscoveredModel {
    /// Exact identifier to pass in `ChatRequest::model` or `CallContext`.
    pub id: String,
    /// Human-readable display name when provided by the upstream API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Upstream owner / organization / provider string (e.g. `"anthropic"`, `"openai"`, `"google"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    /// Maximum input/total context window in tokens, if reported or catalog-enriched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// Maximum output tokens, if reported or catalog-enriched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    /// Local runtime state (`Some(true/false)` for Ollama/LM Studio/vLLM/llama.cpp, `None` for cloud).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaded: Option<bool>,
    /// Quantization tag when running locally (e.g. `"Q4_K_M"`, `"4bit"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// Current VRAM footprint in bytes when reported by local runtimes (e.g. Ollama `/api/ps`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
    /// Active/queued request count when reported by local runtimes (e.g. vLLM `/metrics`, llama.cpp `/slots`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<u32>,
    /// `true` for AWS Bedrock cross-region inference profiles (e.g. `us.anthropic.claude-*`).
    #[serde(default)]
    pub is_inference_profile: bool,
    /// `true` if the model supports chat / content generation (`generateContent`, chat completions, etc.).
    #[serde(default)]
    pub supports_chat: bool,
    /// `true` if the model supports embeddings (`embedContent`, `/embeddings`, Titan/Cohere embed, etc.).
    #[serde(default)]
    pub supports_embeddings: bool,
    /// Explicit tool-calling capability when reported by provider metadata or catalog.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_tools: Option<bool>,
    /// Unix epoch timestamp (seconds) if returned by the upstream API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<i64>,
}

impl DiscoveredModel {
    /// Converts a [`LocalModelInstance`] into a [`DiscoveredModel`].
    pub fn from_local(inst: LocalModelInstance) -> Self {
        let lower = inst.id.to_ascii_lowercase();
        let is_embed = lower.contains("embed") || lower.starts_with("bge-");
        Self {
            id: inst.id,
            display_name: None,
            owned_by: None,
            context_window: inst.active_context_window,
            max_output_tokens: None,
            loaded: Some(inst.loaded),
            quantization: inst.quantization,
            vram_used_bytes: inst.vram_used_bytes,
            queue_depth: inst.queue_depth,
            is_inference_profile: false,
            supports_chat: !is_embed,
            supports_embeddings: is_embed,
            supports_tools: None,
            created_at: None,
        }
    }

    /// A model named `id` with nothing else known.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            ..Self::default()
        }
    }

    /// Sets [`display_name`](Self::display_name).
    #[must_use]
    pub fn with_display_name(mut self, display_name: impl Into<String>) -> Self {
        self.display_name = Some(display_name.into());
        self
    }

    /// Sets [`owned_by`](Self::owned_by).
    #[must_use]
    pub fn with_owned_by(mut self, owned_by: impl Into<String>) -> Self {
        self.owned_by = Some(owned_by.into());
        self
    }

    /// Sets [`context_window`](Self::context_window).
    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = Some(context_window);
        self
    }

    /// Sets [`max_output_tokens`](Self::max_output_tokens).
    #[must_use]
    pub fn with_max_output_tokens(mut self, max_output_tokens: u64) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Sets [`loaded`](Self::loaded).
    #[must_use]
    pub fn with_loaded(mut self, loaded: bool) -> Self {
        self.loaded = Some(loaded);
        self
    }

    /// Sets [`quantization`](Self::quantization).
    #[must_use]
    pub fn with_quantization(mut self, quantization: impl Into<String>) -> Self {
        self.quantization = Some(quantization.into());
        self
    }

    /// Sets [`vram_used_bytes`](Self::vram_used_bytes).
    #[must_use]
    pub fn with_vram_used_bytes(mut self, vram_used_bytes: u64) -> Self {
        self.vram_used_bytes = Some(vram_used_bytes);
        self
    }

    /// Sets [`queue_depth`](Self::queue_depth).
    #[must_use]
    pub fn with_queue_depth(mut self, queue_depth: u32) -> Self {
        self.queue_depth = Some(queue_depth);
        self
    }

    /// Sets [`is_inference_profile`](Self::is_inference_profile).
    #[must_use]
    pub fn with_is_inference_profile(mut self, is_inference_profile: bool) -> Self {
        self.is_inference_profile = is_inference_profile;
        self
    }

    /// Sets [`supports_chat`](Self::supports_chat).
    #[must_use]
    pub fn with_supports_chat(mut self, supports_chat: bool) -> Self {
        self.supports_chat = supports_chat;
        self
    }

    /// Sets [`supports_embeddings`](Self::supports_embeddings).
    #[must_use]
    pub fn with_supports_embeddings(mut self, supports_embeddings: bool) -> Self {
        self.supports_embeddings = supports_embeddings;
        self
    }

    /// Sets [`supports_tools`](Self::supports_tools).
    #[must_use]
    pub fn with_supports_tools(mut self, supports_tools: bool) -> Self {
        self.supports_tools = Some(supports_tools);
        self
    }

    /// Sets [`created_at`](Self::created_at).
    #[must_use]
    pub fn with_created_at(mut self, created_at: i64) -> Self {
        self.created_at = Some(created_at);
        self
    }
}

impl From<LocalModelInstance> for DiscoveredModel {
    fn from(inst: LocalModelInstance) -> Self {
        Self::from_local(inst)
    }
}

/// Optional query controls for model discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelDiscoveryOptions {
    /// When `true`, filter results to chat-capable models (`supports_chat == true`).
    pub chat_only: bool,
    /// Optional provider-specific publisher overrides (e.g. Vertex publishers `["google", "anthropic"]`).
    pub vertex_publishers: Vec<String>,
}

impl ModelDiscoveryOptions {
    /// Sets [`chat_only`](Self::chat_only).
    #[must_use]
    pub fn with_chat_only(mut self, chat_only: bool) -> Self {
        self.chat_only = chat_only;
        self
    }

    /// Sets [`vertex_publishers`](Self::vertex_publishers).
    #[must_use]
    pub fn with_vertex_publishers<I, S>(mut self, publishers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.vertex_publishers = publishers.into_iter().map(Into::into).collect();
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TokenCountInput {
    Chat(Box<ChatRequest>),
    Text { text: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenCountRequest {
    pub model: String,
    pub input: TokenCountInput,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub add_special_tokens: Option<bool>,
}

impl TokenCountRequest {
    pub fn from_chat(req: ChatRequest) -> Self {
        Self {
            model: req.model.clone(),
            input: TokenCountInput::Chat(Box::new(req)),
            add_special_tokens: None,
        }
    }

    pub fn from_text(model: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            input: TokenCountInput::Text { text: text.into() },
            add_special_tokens: None,
        }
    }

    pub fn with_add_special_tokens(mut self, add_special_tokens: bool) -> Self {
        self.add_special_tokens = Some(add_special_tokens);
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenCountResponse {
    pub input_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<u32>>,
    pub meta: ResponseMeta,
}

#[derive(Debug, Clone)]
pub struct RawHttpRequest {
    pub method: http::Method,
    /// Relative path only (e.g. "/v1/responses"); full URLs rejected by `TrustedHostPolicy`.
    pub relative_path: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Bytes>,
}

#[derive(Debug, Clone)]
pub struct RawHttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
}
