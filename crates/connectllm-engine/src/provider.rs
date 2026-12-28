//! Hosted LLM APIs reached with an API key, described as data. Adding one is one constant.

#[cfg(feature = "openai")]
use crate::protocols::MaxTokensField;
use std::borrow::Cow;

/// The wire protocol a [`Provider`] speaks. The API key's header follows from it: a bearer
/// token for the OpenAI protocols, `x-api-key` for Anthropic and `x-goog-api-key` for Gemini.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProviderWire {
    /// OpenAI Responses for chat, with Chat Completions for embeddings and batch.
    #[cfg(feature = "openai")]
    OpenAiResponses { xai: bool },
    /// OpenAI Chat Completions; `rerank` adds a `/rerank` endpoint at the same base URL.
    #[cfg(feature = "openai")]
    OpenAiChat {
        max_tokens_field: MaxTokensField,
        rerank: bool,
    },
    #[cfg(feature = "anthropic")]
    AnthropicMessages,
    #[cfg(feature = "gemini")]
    GeminiGenerate,
    #[cfg(feature = "gemini-interactions")]
    GeminiInteractions,
}

/// A hosted LLM API reached with an API key: its base URL and wire protocol. Register one with
/// [`ClientBuilder::with_provider`](crate::ClientBuilder::with_provider):
///
/// ```no_run
/// # use connectllm_engine::{Client, Provider};
/// # fn run(key: String, proxy_key: String) -> Result<(), connectllm_core::LlmError> {
/// let builder = Client::builder();
/// # #[cfg(feature = "openai")]
/// let builder = builder.with_provider("groq", Provider::GROQ, key)?;
/// # #[cfg(feature = "anthropic")]
/// let builder = builder.with_provider("proxy", Provider::ANTHROPIC.at("https://llm-proxy.internal"), proxy_key)?;
/// let client = builder.build();
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provider {
    pub(crate) base_url: Cow<'static, str>,
    pub(crate) wire: ProviderWire,
}

impl Provider {
    /// OpenAI at `https://api.openai.com/v1`: Responses for chat, Chat Completions for
    /// embeddings and batch.
    #[cfg(feature = "openai")]
    pub const OPENAI: Self = Self::hosted(
        "https://api.openai.com/v1",
        ProviderWire::OpenAiResponses { xai: false },
    );
    /// Anthropic Messages at `https://api.anthropic.com`, key sent as `x-api-key`.
    #[cfg(feature = "anthropic")]
    pub const ANTHROPIC: Self =
        Self::hosted("https://api.anthropic.com", ProviderWire::AnthropicMessages);
    /// Google Gemini (AI Studio) at `https://generativelanguage.googleapis.com/v1beta`, key
    /// sent as `x-goog-api-key`.
    #[cfg(feature = "gemini")]
    pub const GEMINI: Self = Self::hosted(
        "https://generativelanguage.googleapis.com/v1beta",
        ProviderWire::GeminiGenerate,
    );
    /// The Google Gemini Interactions API at `https://generativelanguage.googleapis.com/v1`,
    /// key sent as `x-goog-api-key`: chat through `/interactions`, with the same keys and
    /// models as [`GEMINI`](Self::GEMINI).
    #[cfg(feature = "gemini-interactions")]
    pub const GEMINI_INTERACTIONS: Self = Self::hosted(
        "https://generativelanguage.googleapis.com/v1",
        ProviderWire::GeminiInteractions,
    );
    /// Groq's OpenAI-compatible Chat Completions API.
    #[cfg(feature = "openai")]
    pub const GROQ: Self = Self::chat(
        "https://api.groq.com/openai/v1",
        MaxTokensField::MaxCompletionTokens,
        false,
    );
    /// DeepSeek's OpenAI-compatible Chat Completions API (`deepseek-flash`, `deepseek-v4-pro`).
    /// Output limits go in `max_tokens`, and assistant turns replay their reasoning as
    /// `reasoning_content`, which thinking mode requires once tools are in play.
    #[cfg(feature = "openai")]
    pub const DEEPSEEK: Self = Self::chat(
        "https://api.deepseek.com/v1",
        MaxTokensField::MaxTokens,
        false,
    );
    /// Together AI, with rerank.
    #[cfg(feature = "openai")]
    pub const TOGETHER: Self = Self::chat(
        "https://api.together.xyz/v1",
        MaxTokensField::MaxTokens,
        true,
    );
    /// Fireworks AI, with rerank.
    #[cfg(feature = "openai")]
    pub const FIREWORKS: Self = Self::chat(
        "https://api.fireworks.ai/inference/v1",
        MaxTokensField::MaxCompletionTokens,
        true,
    );
    /// xAI's Responses API at `https://api.x.ai/v1`, with Chat Completions at the same base URL
    /// for embeddings and batch. xAI deprecated Chat Completions for chat, and only the
    /// Responses API carries Grok's encrypted reasoning between turns.
    #[cfg(feature = "openai")]
    pub const XAI: Self = Self::hosted(
        "https://api.x.ai/v1",
        ProviderWire::OpenAiResponses { xai: true },
    );

    const fn hosted(base_url: &'static str, wire: ProviderWire) -> Self {
        Self {
            base_url: Cow::Borrowed(base_url),
            wire,
        }
    }

    #[cfg(feature = "openai")]
    const fn chat(base_url: &'static str, max_tokens_field: MaxTokensField, rerank: bool) -> Self {
        Self::hosted(
            base_url,
            ProviderWire::OpenAiChat {
                max_tokens_field,
                rerank,
            },
        )
    }

    /// Any server that speaks OpenAI Chat Completions with a bearer key and reads `max_tokens`.
    #[cfg(feature = "openai")]
    pub fn openai_compatible(base_url: impl Into<String>) -> Self {
        Self::chat("", MaxTokensField::MaxTokens, false).at(base_url)
    }

    /// The same API at another base URL: a proxy, or a regional or self-hosted deployment.
    pub fn at(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Cow::Owned(base_url.into());
        self
    }

    /// The base URL requests go to; the API key is sent only to its host.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}
