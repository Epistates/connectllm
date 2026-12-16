use crate::ModelPricing;
use serde::{Deserialize, Serialize};

/// How well an endpoint supports a feature for a model.
///
/// Levels are ordered from least to most capable, so they compare with `<` and `>=`. What the
/// engine does with a level below `Native` depends on the call's
/// [`DegradationPolicy`](crate::DegradationPolicy): under `Strict` it refuses the call. Serialized
/// in snake_case (`"best_effort"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CapabilityLevel {
    /// Not available. The default for a capability nobody has declared.
    #[default]
    Unsupported,
    /// Approximated without a guarantee, for example a JSON Schema passed to the model as a
    /// prompt hint.
    BestEffort,
    /// Provided through a translation that keeps the contract, for example a JSON Schema
    /// enforced through a forced tool call.
    Emulated,
    /// The provider supports it directly.
    Native,
}

impl CapabilityLevel {
    /// Whether the feature is available in any form, that is, anything but
    /// [`Unsupported`](Self::Unsupported).
    pub fn is_supported(self) -> bool {
        !matches!(self, Self::Unsupported)
    }
}

/// What an endpoint's batch API accepts for a model.
///
/// The engine checks a [`BatchSubmitRequest`](crate::BatchSubmitRequest) against these limits
/// before submitting it. The default value describes an endpoint with no batch support.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BatchCapabilities {
    /// Whether the endpoint has a batch API at all.
    pub supported: bool,
    /// Accepts [`BatchInput::Inline`](crate::BatchInput::Inline) items in the request.
    pub supports_inline: bool,
    /// Accepts [`BatchInput::JsonlPath`](crate::BatchInput::JsonlPath), uploading the local
    /// file itself or staging it through a [`BlobStager`](crate::BlobStager).
    pub supports_file_upload: bool,
    /// Accepts [`BatchInput::ExternalUri`](crate::BatchInput::ExternalUri) (an object-storage
    /// URI the provider reads and writes directly).
    pub supports_external_uri: bool,
    /// Fewest rows one batch may hold; `None` for no minimum. Checked for inline input.
    pub min_items: Option<u64>,
    /// Most rows one batch may hold; `None` for no maximum. Checked for inline input.
    pub max_items: Option<u64>,
    /// Largest batch input the provider accepts, in bytes; `None` when unknown.
    pub max_bytes: Option<u64>,
    /// Whether prompt-cache discounts apply on top of the batch discount.
    pub cache_stacking: bool,
    /// Whether the batch API honours zero data retention. A context that requires ZDR refuses
    /// to submit a batch to an endpoint without it.
    pub zdr_compatible: bool,
}

/// What a model supports on an endpoint, and its limits.
///
/// Built by the engine's catalog and adapters. A limit of `0` means unknown.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelCapabilities {
    /// Context window in tokens, input and output together; `0` when unknown.
    pub context_window: u64,
    /// Most output tokens one response may contain; `0` when unknown.
    pub max_output_tokens: u64,
    /// Streaming responses ([`ChatModel::chat_stream`](crate::ChatModel::chat_stream)).
    pub streaming: CapabilityLevel,
    /// Tool (function) calling.
    pub tools: CapabilityLevel,
    /// Structured output through [`ResponseFormat::JsonSchema`](crate::ResponseFormat::JsonSchema).
    pub json_schema: CapabilityLevel,
    /// Reasoning controls ([`ReasoningConfig`](crate::ReasoningConfig)) and reasoning output.
    pub reasoning: CapabilityLevel,
    /// Prompt caching through [`CacheControl`](crate::CacheControl) breakpoints or automatic
    /// prefix caching.
    pub prompt_caching: CapabilityLevel,
    /// Token log probabilities ([`LogProbRequest`](crate::LogProbRequest)).
    pub logprobs: CapabilityLevel,
    /// Image input.
    pub vision: CapabilityLevel,
    /// Audio input.
    pub audio_in: CapabilityLevel,
    /// Embedding generation ([`EmbeddingModel`](crate::EmbeddingModel)).
    pub embeddings: CapabilityLevel,
    /// Document reranking ([`RerankModel`](crate::RerankModel)).
    pub rerank: CapabilityLevel,
    /// The batch API's limits for this model.
    pub batch: BatchCapabilities,
    /// Whether the provider offers zero data retention for this model.
    pub zdr: bool,
    /// Whether the model runs on a local runtime (Ollama, LM Studio, llama.cpp, vLLM) rather
    /// than a cloud API.
    pub local: bool,
    /// Whether the model signs each thinking block with a fingerprint of what came before it
    /// (Anthropic preserved thinking). A block fails the prefix check if the system prompt,
    /// the tools or an earlier message changed after the model produced it, which can fail the
    /// request; keep the conversation append-only and see
    /// [`PrefixMismatchBehavior`](crate::PrefixMismatchBehavior).
    #[serde(default)]
    pub preserved_thinking: bool,
    /// Whether the model on this protocol takes a system message in the middle of a
    /// conversation, in place (see [`Message::clear_at`](crate::Message::clear_at)): Anthropic
    /// Messages and Bedrock InvokeModel on the Claude models that accept it. When false, the
    /// adapters send such a message as a user message at the same position (or refuse it under
    /// [`DegradationPolicy::Strict`](crate::DegradationPolicy::Strict)); they never move it.
    #[serde(default)]
    pub mid_conversation_system: bool,
}

impl ModelCapabilities {
    /// Sets [`context_window`](Self::context_window).
    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = context_window;
        self
    }

    /// Sets [`max_output_tokens`](Self::max_output_tokens).
    #[must_use]
    pub fn with_max_output_tokens(mut self, max_output_tokens: u64) -> Self {
        self.max_output_tokens = max_output_tokens;
        self
    }

    /// Sets [`streaming`](Self::streaming).
    #[must_use]
    pub fn with_streaming(mut self, streaming: CapabilityLevel) -> Self {
        self.streaming = streaming;
        self
    }

    /// Sets [`tools`](Self::tools).
    #[must_use]
    pub fn with_tools(mut self, tools: CapabilityLevel) -> Self {
        self.tools = tools;
        self
    }

    /// Sets [`json_schema`](Self::json_schema).
    #[must_use]
    pub fn with_json_schema(mut self, json_schema: CapabilityLevel) -> Self {
        self.json_schema = json_schema;
        self
    }

    /// Sets [`reasoning`](Self::reasoning).
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: CapabilityLevel) -> Self {
        self.reasoning = reasoning;
        self
    }

    /// Sets [`prompt_caching`](Self::prompt_caching).
    #[must_use]
    pub fn with_prompt_caching(mut self, prompt_caching: CapabilityLevel) -> Self {
        self.prompt_caching = prompt_caching;
        self
    }

    /// Sets [`logprobs`](Self::logprobs).
    #[must_use]
    pub fn with_logprobs(mut self, logprobs: CapabilityLevel) -> Self {
        self.logprobs = logprobs;
        self
    }

    /// Sets [`vision`](Self::vision).
    #[must_use]
    pub fn with_vision(mut self, vision: CapabilityLevel) -> Self {
        self.vision = vision;
        self
    }

    /// Sets [`audio_in`](Self::audio_in).
    #[must_use]
    pub fn with_audio_in(mut self, audio_in: CapabilityLevel) -> Self {
        self.audio_in = audio_in;
        self
    }

    /// Sets [`embeddings`](Self::embeddings).
    #[must_use]
    pub fn with_embeddings(mut self, embeddings: CapabilityLevel) -> Self {
        self.embeddings = embeddings;
        self
    }

    /// Sets [`rerank`](Self::rerank).
    #[must_use]
    pub fn with_rerank(mut self, rerank: CapabilityLevel) -> Self {
        self.rerank = rerank;
        self
    }

    /// Sets [`batch`](Self::batch).
    #[must_use]
    pub fn with_batch(mut self, batch: BatchCapabilities) -> Self {
        self.batch = batch;
        self
    }

    /// Sets [`zdr`](Self::zdr).
    #[must_use]
    pub fn with_zdr(mut self, zdr: bool) -> Self {
        self.zdr = zdr;
        self
    }

    /// Sets [`local`](Self::local).
    #[must_use]
    pub fn with_local(mut self, local: bool) -> Self {
        self.local = local;
        self
    }

    /// Sets [`mid_conversation_system`](Self::mid_conversation_system).
    #[must_use]
    pub fn with_mid_conversation_system(mut self, mid_conversation_system: bool) -> Self {
        self.mid_conversation_system = mid_conversation_system;
        self
    }

    /// Sets [`preserved_thinking`](Self::preserved_thinking).
    #[must_use]
    pub fn with_preserved_thinking(mut self, preserved_thinking: bool) -> Self {
        self.preserved_thinking = preserved_thinking;
        self
    }
}

/// The HTTP dialect an endpoint speaks. Serialized in snake_case (`"anthropic_messages"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WireProtocol {
    /// OpenAI Responses API (`/v1/responses`) and compatible servers.
    OpenResponses,
    /// OpenAI Chat Completions (`/v1/chat/completions`) and the many servers that copy it.
    OpenAiChat,
    /// Anthropic Messages (`/v1/messages`).
    AnthropicMessages,
    /// Google Gemini API `generateContent`.
    GeminiGenerate,
    /// Google Gemini Interactions API (`/interactions`).
    GeminiInteractions,
    /// AWS Bedrock Converse.
    BedrockConverse,
    /// AWS Bedrock InvokeModel with an Anthropic Messages body, for Claude models.
    BedrockInvoke,
    /// Gemini models on Google Cloud Vertex AI.
    VertexGenerate,
    /// Ollama's native API (`/api/chat`).
    OllamaNative,
    /// LM Studio's native API (`/api/v1/chat`).
    LmStudioNative,
    /// llama.cpp server's native endpoints.
    LlamaCppNative,
    /// vLLM's native endpoints.
    VllmNative,
    /// A protocol implemented outside the built-in adapters.
    Custom,
}

/// A model's id, other names, capabilities and price in one record.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelSpec {
    /// The model id, as passed in [`ChatRequest::model`](crate::ChatRequest::model).
    pub id: String,
    /// Other names that resolve to this model. Omitted from JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// What the model supports.
    pub capabilities: ModelCapabilities,
    /// Token prices; `None` when unknown. Omitted from JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<ModelPricing>,
}
