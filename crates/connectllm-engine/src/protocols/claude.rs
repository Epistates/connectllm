//! Claude rules shared by the Anthropic Messages and Bedrock Converse adapters: model-id
//! parsing, thinking settings and stop reasons, so the two can't drift apart.

use connectllm_core::{
    CallContext, ErrorProvenance, FinishReason, LlmError, ReasoningConfig, ReasoningEffort,
};
use serde_json::{Map, Value, json};

/// `max_tokens` when the request sets none.
pub(crate) const DEFAULT_MAX_TOKENS: u32 = 4096;

/// The stop reasons Anthropic Messages and Bedrock Converse share.
pub(crate) fn map_claude_stop_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("end_turn" | "stop_sequence") => FinishReason::Stop,
        Some("max_tokens" | "model_context_window_exceeded") => FinishReason::Length,
        Some("tool_use") => FinishReason::ToolCalls,
        _ => FinishReason::Unknown,
    }
}

/// A Claude model id broken into family and version, whatever the provider's naming:
/// `claude-opus-4-8`, `claude-haiku-4-5-20251001`, `claude-3-7-sonnet-20250219`,
/// Bedrock `us.anthropic.claude-sonnet-4-5-20250929-v1:0` or Vertex `claude-opus-4-5@20251101`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ClaudeModel {
    pub family: String,
    pub major: u32,
    pub minor: u32,
}

pub(crate) fn parse_claude_model(model: &str) -> Option<ClaudeModel> {
    let lower = model.to_ascii_lowercase();
    let rest = &lower[lower.find("claude-")? + "claude-".len()..];
    let tokens: Vec<&str> = rest
        .split(['-', '@', ':', '.'])
        .filter(|t| !t.is_empty())
        .collect();
    // Dates (`20251001`) and Bedrock suffixes (`v1`) are not version numbers.
    let version =
        |t: &str| -> Option<u32> { (t.len() <= 2).then(|| t.parse::<u32>().ok()).flatten() };
    let is_name = |t: &str| t.chars().all(|c| c.is_ascii_alphabetic());
    let first = *tokens.first()?;
    let (family, major, minor) = if is_name(first) {
        let major = version(tokens.get(1)?)?;
        let minor = tokens.get(2).and_then(|t| version(t)).unwrap_or(0);
        (first.to_string(), major, minor)
    } else {
        let major = version(first)?;
        let minor = tokens.get(1).and_then(|t| version(t));
        let name_at = if minor.is_some() { 2 } else { 1 };
        let family = tokens
            .get(name_at)
            .filter(|t| is_name(t))
            .map(|t| t.to_string())
            .unwrap_or_default();
        (family, major, minor.unwrap_or(0))
    };
    Some(ClaudeModel {
        family,
        major,
        minor,
    })
}

/// How a Claude model takes thinking settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingForm {
    /// `{"type": "enabled", "budget_tokens": n}`; effort maps to a budget.
    Budget,
    /// `{"type": "adaptive"}` plus `output_config.effort`. Claude 4.6 still accepts an explicit
    /// budget, which the plan keeps when the request gives one.
    Adaptive,
}

/// How thinking is turned off on a Claude model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingOff {
    /// Thinking is off unless asked for, so omitting `thinking` turns it off.
    Omit,
    /// Thinking is on by default; `{"type": "disabled"}` turns it off.
    Disabled,
    /// As `Disabled`, but only at effort `high` or below.
    DisabledUpToHigh,
    /// Thinking is on by default; `{"type": "between_tools"}` turns it off, only at effort
    /// `high` or below and with no other `thinking` field.
    BetweenToolsUpToHigh,
    /// Thinking is always on; effort is the only control.
    Impossible,
}

/// Which `output_config.effort` levels a Claude model accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EffortLevels {
    /// No effort parameter (it errors); effort maps to a thinking budget instead.
    Budget,
    /// `low`, `medium`, `high` and `max`.
    NoXHigh,
    /// `low`, `medium`, `high`, `xhigh` and `max`.
    Full,
}

/// Whether and how a Claude model offers fast mode (`speed: "fast"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FastMode {
    /// `speed: "fast"` is rejected.
    Unsupported,
    /// A research preview behind the `fast-mode-2026-02-01` beta.
    Beta,
    /// A top-level parameter with no beta.
    Native,
}

/// The beta flag fast mode needs on models where it is a research preview.
#[cfg(feature = "anthropic")]
pub(crate) const FAST_MODE_BETA: &str = "fast-mode-2026-02-01";

/// The beta flag `thinking.block_binding` and the response's `input_transformations` need.
pub(crate) const BLOCK_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

/// The beta flag a turn-scoped (`clear_at`) system message needs.
#[cfg(feature = "anthropic")]
pub(crate) const CLEAR_AT_BETA: &str = "mid-conversation-system-clear-at-2026-08-21";

/// The beta flag a tool change that defines a tool in a system message needs. It also covers
/// changes that only name tools.
#[cfg(feature = "anthropic")]
pub(crate) const INLINE_TOOLS_BETA: &str = "inline-tools-2026-09-15";

/// The beta flag a tool change that only names declared tools needs, on platforms without
/// `inline-tools-2026-09-15`.
#[cfg(feature = "anthropic")]
pub(crate) const TOOL_CHANGES_BETA: &str = "mid-conversation-tool-changes-2026-07-01";

/// The beta flag an `mcp_toolset` defined in a tool change needs beside `INLINE_TOOLS_BETA`.
#[cfg(feature = "anthropic")]
pub(crate) const MCP_CLIENT_BETA: &str = "mcp-client-2026-09-15";

/// What one Claude model accepts, from a single table that the Anthropic Messages and Bedrock
/// Converse adapters both consult, so their rules can't drift apart.
///
/// [`for_model`](Self::for_model) keys it by the family and version
/// [`parse_claude_model`] reads from the id; ids it can't read (inference-profile ARNs,
/// aliases) get [`LEGACY`](Self::LEGACY), which enforces nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClaudeRules {
    /// The thinking form.
    pub thinking: ThinkingForm,
    /// How thinking is turned off, which also says whether it runs by default.
    pub thinking_off: ThinkingOff,
    /// The effort levels accepted.
    pub effort: EffortLevels,
    /// `temperature`, `top_p` and `top_k` are accepted (Claude 4.7 and later reject them).
    pub sampling: bool,
    /// `tool_choice` `any` and `tool` are accepted.
    pub forced_tool_choice: bool,
    /// `thinking.display` (`summarized` / `omitted`) is accepted.
    pub thinking_display: bool,
    /// A trailing assistant message (prefill) is accepted.
    pub prefill: bool,
    /// Priority Tier capacity can serve the model.
    pub priority_tier: bool,
    /// Fast mode.
    pub fast_mode: FastMode,
    /// `inference_geo` is accepted (Claude 4.6 and later).
    pub inference_geo: bool,
    /// The dynamic-filtering web tools (`web_search_20260318`, `web_fetch_20260318`) and
    /// `code_execution_20260521` are accepted (Claude 4.6 and later).
    pub current_server_tools: bool,
    /// Compaction on the Messages API, both on demand (`compaction`, beta
    /// `compact-2026-09-04`) and at a token threshold (`compact_20260112`, beta
    /// `compact-2026-01-12`): Opus and Sonnet 4.6 and later, Haiku 5.5, Fable and Mythos.
    pub compaction: bool,
    /// Server-side refusal fallbacks (`fallbacks`, beta `server-side-fallback-2026-07-01`):
    /// the models with classifier refusals except Haiku 5.5, which has none (Opus 5 and 5.5,
    /// Sonnet 5.5, Fable and Mythos).
    pub refusal_fallbacks: bool,
    /// Preserved thinking: each thinking block is bound to what came before it, and
    /// `thinking.block_binding` is accepted (Fable and Mythos 5.1 and later, Opus, Sonnet and
    /// Haiku 5.5 and later).
    pub preserved_thinking: bool,
    /// Mid-conversation `role: "system"` messages are accepted on the Messages API (Fable and
    /// Mythos 5, Opus 4.8 and later, Sonnet and Haiku 5.5 and later; Sonnet 5 is the one
    /// current model that rejects them).
    pub mid_conversation_system: bool,
}

impl ClaudeRules {
    /// Rules for a model id that doesn't parse: nothing is enforced and thinking keeps the
    /// budget form, so the provider decides.
    pub(crate) const LEGACY: Self = Self {
        thinking: ThinkingForm::Budget,
        thinking_off: ThinkingOff::Omit,
        effort: EffortLevels::Budget,
        sampling: true,
        forced_tool_choice: true,
        thinking_display: false,
        prefill: true,
        priority_tier: true,
        fast_mode: FastMode::Unsupported,
        inference_geo: true,
        current_server_tools: false,
        compaction: false,
        refusal_fallbacks: false,
        preserved_thinking: false,
        mid_conversation_system: false,
    };

    /// Claude 4.7 and later share these; each model's row changes what differs.
    const MODERN: Self = Self {
        thinking: ThinkingForm::Adaptive,
        thinking_off: ThinkingOff::Omit,
        effort: EffortLevels::Full,
        sampling: false,
        forced_tool_choice: true,
        thinking_display: true,
        prefill: false,
        priority_tier: false,
        fast_mode: FastMode::Unsupported,
        inference_geo: true,
        current_server_tools: true,
        compaction: true,
        refusal_fallbacks: false,
        preserved_thinking: false,
        mid_conversation_system: false,
    };

    /// The rules for `model`, or `None` when the id doesn't name a Claude model this table
    /// can read.
    pub(crate) fn for_model(model: &str) -> Option<Self> {
        let (family, version) = match parse_claude_model(model) {
            Some(m) => (m.family, (m.major, m.minor)),
            None => {
                // `claude-mythos-preview` and similar carry no version number.
                let lower = model.to_ascii_lowercase();
                let family = ["fable", "mythos"]
                    .into_iter()
                    .find(|f| lower.contains(&format!("claude-{f}")))?;
                (family.to_string(), (5, 0))
            }
        };
        let modern = Self::MODERN;
        Some(match family.as_str() {
            "fable" | "mythos" => Self {
                thinking_off: ThinkingOff::Impossible,
                forced_tool_choice: version < (5, 1),
                priority_tier: family == "fable" && version < (5, 1),
                fast_mode: if version >= (5, 2) {
                    FastMode::Native
                } else {
                    FastMode::Unsupported
                },
                refusal_fallbacks: true,
                preserved_thinking: version >= (5, 1),
                mid_conversation_system: true,
                ..modern
            },
            "opus" if version >= (5, 5) => Self {
                thinking_off: ThinkingOff::Impossible,
                forced_tool_choice: false,
                fast_mode: FastMode::Native,
                refusal_fallbacks: true,
                preserved_thinking: true,
                mid_conversation_system: true,
                ..modern
            },
            "opus" if version >= (5, 0) => Self {
                thinking_off: ThinkingOff::DisabledUpToHigh,
                fast_mode: FastMode::Beta,
                refusal_fallbacks: true,
                mid_conversation_system: true,
                ..modern
            },
            "opus" if version >= (4, 7) => Self {
                priority_tier: true,
                mid_conversation_system: version >= (4, 8),
                ..modern
            },
            "sonnet" if version >= (5, 5) => Self {
                thinking_off: ThinkingOff::BetweenToolsUpToHigh,
                forced_tool_choice: false,
                refusal_fallbacks: true,
                preserved_thinking: true,
                mid_conversation_system: true,
                ..modern
            },
            "sonnet" if version >= (5, 0) => Self {
                thinking_off: ThinkingOff::Disabled,
                ..modern
            },
            "haiku" if version >= (5, 0) => Self {
                thinking_off: ThinkingOff::DisabledUpToHigh,
                preserved_thinking: version >= (5, 5),
                mid_conversation_system: version >= (5, 5),
                ..modern
            },
            "opus" | "sonnet" if version == (4, 6) => Self {
                effort: EffortLevels::NoXHigh,
                sampling: true,
                thinking_display: false,
                priority_tier: true,
                ..modern
            },
            // A family this table doesn't know yet, numbered like current models: assume the
            // strictest current rules.
            _ if version >= (5, 0) => Self {
                thinking_off: ThinkingOff::Impossible,
                forced_tool_choice: false,
                ..modern
            },
            _ => Self {
                prefill: true,
                inference_geo: version >= (4, 6),
                current_server_tools: version >= (4, 6),
                ..Self::LEGACY
            },
        })
    }

    /// [`for_model`](Self::for_model), or [`LEGACY`](Self::LEGACY) for ids it can't read.
    pub(crate) fn for_model_or_legacy(model: &str) -> Self {
        Self::for_model(model).unwrap_or(Self::LEGACY)
    }

    /// Whether the model thinks when the request omits `thinking`.
    pub(crate) fn thinks_by_default(&self) -> bool {
        self.thinking_off != ThinkingOff::Omit
    }

    /// The `thinking` value that turns thinking off at the model's default effort, if one
    /// exists. `None` for models where omitting it already does, or nothing can.
    fn off_switch(&self) -> Option<Value> {
        match self.thinking_off {
            ThinkingOff::Disabled | ThinkingOff::DisabledUpToHigh => {
                Some(json!({ "type": "disabled" }))
            }
            ThinkingOff::BetweenToolsUpToHigh => Some(json!({ "type": "between_tools" })),
            ThinkingOff::Omit | ThinkingOff::Impossible => None,
        }
    }
}

/// Applies the call's degradation policy to something `model` can't take: under
/// [`Strict`](connectllm_core::DegradationPolicy::Strict) an
/// [`LlmError::UnsupportedCapability`] naming `capability`, otherwise `warning` is recorded and
/// the caller drops or rewrites the input.
pub(crate) fn degrade(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    capability: impl Into<String>,
    warning: impl Into<String>,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
        return Err(LlmError::unsupported(capability, endpoint, model));
    }
    warnings.push(warning.into());
    Ok(())
}

/// Removes the sampling fields `model` rejects (`temperature`, `top_p`, `top_k` on Claude 4.7
/// and later) from `body`, subject to the degradation policy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enforce_claude_sampling(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    rules: &ClaudeRules,
    body: &mut Map<String, Value>,
    keys: &[&str],
    provider: &str,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    if rules.sampling {
        return Ok(());
    }
    for key in keys {
        if body.contains_key(*key) {
            degrade(
                ctx,
                endpoint,
                model,
                format!("`{key}` on {model}"),
                format!("{provider} `{model}` rejects `{key}`; dropped"),
                warnings,
            )?;
            body.remove(*key);
        }
    }
    Ok(())
}

/// The most `cache_control` breakpoints one Claude request may carry.
pub(crate) const MAX_CACHE_BREAKPOINTS: usize = 4;

/// How many of `found` cache breakpoints to remove, earliest first, so a request keeps the
/// [`MAX_CACHE_BREAKPOINTS`] closest to its end; subject to the degradation policy.
pub(crate) fn excess_cache_breakpoints(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    found: usize,
    provider: &str,
    warnings: &mut Vec<String>,
) -> Result<usize, LlmError> {
    if found <= MAX_CACHE_BREAKPOINTS {
        return Ok(0);
    }
    let excess = found - MAX_CACHE_BREAKPOINTS;
    degrade(
        ctx,
        endpoint,
        model,
        format!("{found} cache breakpoints (at most {MAX_CACHE_BREAKPOINTS})"),
        format!(
            "{provider} allows at most {MAX_CACHE_BREAKPOINTS} cache breakpoints; dropped the first {excess} of {found}"
        ),
        warnings,
    )?;
    Ok(excess)
}

/// Rejects or allows a trailing assistant message (prefill), which Claude 4.6 and later
/// reject. Returns whether the caller should drop it.
pub(crate) fn drop_prefill(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    rules: &ClaudeRules,
    provider: &str,
    warnings: &mut Vec<String>,
) -> Result<bool, LlmError> {
    if rules.prefill {
        return Ok(false);
    }
    degrade(
        ctx,
        endpoint,
        model,
        format!("assistant prefill on {model}"),
        format!("{provider} `{model}` rejects a trailing assistant message (prefill); dropped it"),
        warnings,
    )?;
    Ok(true)
}

/// Whether `rules` force a downgrade of a forced tool choice (`any` / `tool`) to `auto`,
/// subject to the degradation policy. The caller rewrites the choice when this returns true.
pub(crate) fn downgrade_forced_tool_choice(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    rules: &ClaudeRules,
    provider: &str,
    warnings: &mut Vec<String>,
) -> Result<bool, LlmError> {
    if rules.forced_tool_choice {
        return Ok(false);
    }
    degrade(
        ctx,
        endpoint,
        model,
        format!("forced tool_choice on {model}"),
        format!(
            "{provider} `{model}` rejects forced tool_choice (`any` / `tool`); sent `auto` instead"
        ),
        warnings,
    )?;
    Ok(true)
}

pub(crate) fn budget_to_effort(budget: u32) -> &'static str {
    if budget <= 4_096 {
        "low"
    } else if budget <= 12_288 {
        "medium"
    } else if budget <= 24_576 {
        "high"
    } else if budget <= 49_152 {
        "xhigh"
    } else {
        "max"
    }
}

/// The thinking settings for one Claude request, shared by the Anthropic Messages and Bedrock
/// Converse adapters so their rules can't drift apart.
#[derive(Debug, Default)]
pub(crate) struct ClaudeThinkingPlan {
    /// The `thinking` object to send, if any.
    pub thinking: Option<Value>,
    /// `output_config.effort`.
    pub effort: Option<&'static str>,
    /// A raised `max_tokens`, when the thinking budget needs room for the answer.
    pub max_tokens: Option<u32>,
}

impl ClaudeThinkingPlan {
    /// Whether the plan turns thinking on explicitly, which rules out custom sampling.
    pub(crate) fn thinking_on(&self) -> bool {
        self.thinking
            .as_ref()
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str)
            .is_some_and(|t| t == "adaptive" || t == "enabled")
    }
}

/// Plans the `thinking` and effort fields for a Claude request.
///
/// With no reasoning config nothing is sent, so the model's default applies (Opus 4.7 and 4.8
/// don't think, Claude 5.x and Fable do), except that a forced tool choice turns default
/// thinking off where the model allows it. [`ReasoningEffort::None`] sends the model's off
/// switch; on models that can't stop thinking it falls back to effort `low`, subject to the
/// degradation policy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_claude_thinking(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    rules: &ClaudeRules,
    reasoning: Option<&ReasoningConfig>,
    forced_tool_choice: bool,
    max_output_tokens: Option<u32>,
    provider: &str,
    warnings: &mut Vec<String>,
) -> Result<ClaudeThinkingPlan, LlmError> {
    let Some(reasoning) = reasoning else {
        if forced_tool_choice
            && rules.thinks_by_default()
            && let Some(off) = rules.off_switch()
        {
            warnings.push(format!(
                "{provider} `{model}` thinks by default, which forced tool_choice rules out; sent thinking off"
            ));
            return Ok(ClaudeThinkingPlan {
                thinking: Some(off),
                ..ClaudeThinkingPlan::default()
            });
        }
        return Ok(ClaudeThinkingPlan::default());
    };
    let wants_off = matches!(reasoning.effort, Some(ReasoningEffort::None))
        && reasoning.budget_tokens.is_none();
    if wants_off {
        return plan_thinking_off(ctx, endpoint, model, rules, provider, warnings);
    }
    // Claude 4.6 keeps an explicit budget as a transitional escape hatch.
    let budget_form = rules.thinking == ThinkingForm::Budget
        || (rules.effort == EffortLevels::NoXHigh && reasoning.budget_tokens.is_some());

    let budget = if budget_form {
        reasoning.budget_tokens.or_else(|| {
            reasoning.effort.and_then(|eff| match eff {
                ReasoningEffort::None => None,
                // The smallest budget Anthropic accepts.
                ReasoningEffort::Minimal => Some(1_024),
                ReasoningEffort::Low => Some(2_048),
                ReasoningEffort::Medium => Some(8_192),
                ReasoningEffort::High => Some(16_384),
                ReasoningEffort::XHigh => Some(24_576),
                ReasoningEffort::Max => Some(32_768),
                // A newer effort level is left to the provider default.
                _ => None,
            })
        })
    } else {
        None
    };
    if budget_form && budget.is_none() {
        return Ok(ClaudeThinkingPlan::default());
    }
    let mode = if budget_form { "extended" } else { "adaptive" };
    // Thinking rules out a forced tool choice, unless the model can't stop thinking.
    if forced_tool_choice && rules.thinking_off != ThinkingOff::Impossible {
        if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
            return Err(LlmError::InvalidRequest {
                message: format!(
                    "{provider} {mode} thinking cannot be combined with forced tool_choice (`any` or `tool`)"
                ),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(endpoint.to_string())
                        .with_model(model.to_string()),
                ),
            });
        }
        warnings.push(format!(
            "{provider} {mode} thinking is incompatible with forced tool_choice; omitting thinking"
        ));
        return Ok(ClaudeThinkingPlan {
            thinking: rules.off_switch(),
            ..ClaudeThinkingPlan::default()
        });
    }

    if !budget_form {
        let mut effort = match reasoning.effort {
            Some(ReasoningEffort::Minimal) => {
                warnings.push(format!(
                    "{provider} has no `minimal` effort; sent `low`, its least"
                ));
                Some("low")
            }
            Some(ReasoningEffort::XHigh) if rules.effort == EffortLevels::NoXHigh => {
                warnings.push(format!(
                    "{provider} `{model}` has no `xhigh` effort; sent `high`"
                ));
                Some("high")
            }
            Some(ReasoningEffort::None) | None => None,
            Some(other) => Some(other.as_str()),
        };
        if let Some(budget) = reasoning.budget_tokens {
            warnings.push(format!(
                "{provider} Claude 4.7+/5.x deprecates manual thinking.budget_tokens; using adaptive thinking"
            ));
            effort = effort.or(Some(budget_to_effort(budget)));
        }
        let mut thinking = json!({ "type": "adaptive" });
        if rules.thinking_display
            && let Some(include) = reasoning.include_thoughts
        {
            thinking["display"] = Value::from(if include { "summarized" } else { "omitted" });
        }
        return Ok(ClaudeThinkingPlan {
            thinking: Some(thinking),
            effort,
            max_tokens: None,
        });
    }

    let raw_budget = budget.unwrap_or(1024);
    let budget = if raw_budget < 1024 {
        warnings.push(format!(
            "{provider} requires thinking.budget_tokens >= 1024 ({raw_budget}); clamped to 1024"
        ));
        1024
    } else {
        raw_budget
    };
    let max_tokens = match max_output_tokens {
        None => Some(budget.saturating_add(DEFAULT_MAX_TOKENS)),
        Some(max_tok) if max_tok <= budget => {
            let adjusted = budget.saturating_add(1024);
            warnings.push(format!(
                "{provider} requires max_tokens > thinking.budget_tokens ({max_tok} <= {budget}); bumped max_tokens to {adjusted}"
            ));
            Some(adjusted)
        }
        Some(_) => None,
    };
    Ok(ClaudeThinkingPlan {
        thinking: Some(json!({ "type": "enabled", "budget_tokens": budget })),
        effort: None,
        max_tokens,
    })
}

/// Adds `thinking.block_binding.prefix_mismatch_behavior` to `plan` when the request sets
/// [`ReasoningConfig::prefix_mismatch_behavior`].
///
/// The setting needs thinking on, and a reasoning config with no effort already plans adaptive
/// thinking, so only a request whose thinking is off (the model's off switch, a forced tool
/// choice, or a budget-only model with no budget) fails here with an
/// [`LlmError::InvalidRequest`], where the provider would answer with a 400. The caller adds
/// [`BLOCK_BINDING_BETA`].
pub(crate) fn apply_block_binding(
    endpoint: &str,
    model: &str,
    reasoning: Option<&ReasoningConfig>,
    plan: &mut ClaudeThinkingPlan,
) -> Result<(), LlmError> {
    let Some(behavior) = reasoning.and_then(|r| r.prefix_mismatch_behavior) else {
        return Ok(());
    };
    if !plan.thinking_on() {
        return Err(LlmError::InvalidRequest {
            message: format!(
                "`prefix_mismatch_behavior` needs thinking on, and thinking is off for `{model}`; \
                 turn thinking on or leave the setting unset"
            ),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(endpoint.to_string()).with_model(model.to_string()),
            ),
        });
    }
    if let Some(thinking) = plan.thinking.as_mut() {
        thinking["block_binding"] = json!({ "prefix_mismatch_behavior": behavior.as_str() });
    }
    Ok(())
}

/// The plan for [`ReasoningEffort::None`]: the model's off switch, nothing where omitting
/// `thinking` is already off, or effort `low` where thinking can't be turned off.
fn plan_thinking_off(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    rules: &ClaudeRules,
    provider: &str,
    warnings: &mut Vec<String>,
) -> Result<ClaudeThinkingPlan, LlmError> {
    if rules.thinking_off == ThinkingOff::Impossible {
        degrade(
            ctx,
            endpoint,
            model,
            format!("turning thinking off on {model}"),
            format!("{provider} `{model}` can't turn thinking off; sent effort `low` instead"),
            warnings,
        )?;
        return Ok(ClaudeThinkingPlan {
            effort: Some("low"),
            ..ClaudeThinkingPlan::default()
        });
    }
    Ok(ClaudeThinkingPlan {
        thinking: rules.off_switch(),
        ..ClaudeThinkingPlan::default()
    })
}

/// Claude thinking forbids a custom temperature (other than 1.0) and `top_p`.
pub(crate) fn strip_thinking_incompatible_sampling(
    body: &mut Map<String, Value>,
    temperature_key: &str,
    top_p_key: &str,
    provider: &str,
    warnings: &mut Vec<String>,
) {
    if body
        .get(temperature_key)
        .and_then(Value::as_f64)
        .is_some_and(|t| (t - 1.0).abs() > f64::EPSILON)
    {
        body.remove(temperature_key);
        warnings.push(format!(
            "{provider} extended thinking forbids custom temperature; dropped"
        ));
    }
    if body.remove(top_p_key).is_some() {
        warnings.push(format!(
            "{provider} extended thinking forbids top_p; dropped"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(model: &str) -> (String, u32, u32) {
        let m = parse_claude_model(model).unwrap_or_else(|| panic!("{model} did not parse"));
        (m.family, m.major, m.minor)
    }

    #[test]
    fn parses_claude_ids_in_every_published_form() {
        let cases = [
            ("claude-opus-4-8", "opus", 4, 8),
            ("claude-haiku-4-5-20251001", "haiku", 4, 5),
            ("claude-sonnet-5-5", "sonnet", 5, 5),
            ("claude-sonnet-4-20250514", "sonnet", 4, 0),
            ("claude-3-7-sonnet-20250219", "sonnet", 3, 7),
            (
                "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                "sonnet",
                4,
                5,
            ),
            ("claude-opus-4-5@20251101", "opus", 4, 5),
            ("claude-fable-5", "fable", 5, 0),
        ];
        for (model, family, major, minor) in cases {
            assert_eq!(parsed(model), (family.to_string(), major, minor), "{model}");
        }
        assert!(parse_claude_model("gpt-5.4").is_none());
        assert!(parse_claude_model("claude").is_none());
    }

    fn rules(model: &str) -> ClaudeRules {
        ClaudeRules::for_model(model).unwrap_or_else(|| panic!("{model} has no rules"))
    }

    #[test]
    fn adaptive_thinking_starts_at_claude_4_6() {
        for model in [
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-haiku-5-0",
            "claude-mythos-1",
            "claude-mythos-preview",
        ] {
            assert_eq!(rules(model).thinking, ThinkingForm::Adaptive, "{model}");
        }
        assert_eq!(
            rules("claude-haiku-4-5-20251001").thinking,
            ThinkingForm::Budget
        );
        assert!(
            ClaudeRules::for_model("arn:aws:bedrock:us-east-1:1:application-inference-profile/x")
                .is_none()
        );
        assert_eq!(
            ClaudeRules::for_model_or_legacy("arn:aws:bedrock:us-east-1:1:x"),
            ClaudeRules::LEGACY
        );
    }

    #[test]
    fn rules_table_matches_the_published_model_differences() {
        // Sampling: rejected from 4.7 on.
        for model in ["claude-opus-4-7", "claude-sonnet-5", "claude-fable-5-2"] {
            assert!(!rules(model).sampling, "{model}");
        }
        for model in ["claude-sonnet-4-6", "claude-haiku-4-5"] {
            assert!(rules(model).sampling, "{model}");
        }
        // Forced tool choice: rejected on Opus/Sonnet 5.5, Fable/Mythos 5.1+.
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-1",
            "claude-mythos-5-2",
        ] {
            assert!(!rules(model).forced_tool_choice, "{model}");
        }
        for model in ["claude-opus-5", "claude-haiku-5-5", "claude-fable-5"] {
            assert!(rules(model).forced_tool_choice, "{model}");
        }
        // Thinking off switches.
        let off = |m: &str| rules(m).thinking_off;
        assert_eq!(off("claude-opus-4-8"), ThinkingOff::Omit);
        assert_eq!(off("claude-sonnet-5"), ThinkingOff::Disabled);
        assert_eq!(off("claude-opus-5"), ThinkingOff::DisabledUpToHigh);
        assert_eq!(off("claude-haiku-5-5"), ThinkingOff::DisabledUpToHigh);
        assert_eq!(off("claude-sonnet-5-5"), ThinkingOff::BetweenToolsUpToHigh);
        assert_eq!(off("claude-opus-5-5"), ThinkingOff::Impossible);
        assert_eq!(off("claude-fable-5-2"), ThinkingOff::Impossible);
        // Effort levels and prefill.
        assert_eq!(rules("claude-opus-4-6").effort, EffortLevels::NoXHigh);
        assert_eq!(rules("claude-opus-4-7").effort, EffortLevels::Full);
        assert_eq!(rules("claude-sonnet-4-5").effort, EffortLevels::Budget);
        assert!(!rules("claude-sonnet-4-6").prefill);
        assert!(rules("claude-sonnet-4-5").prefill);
        // Fast mode and Priority Tier.
        assert_eq!(rules("claude-opus-5-5").fast_mode, FastMode::Native);
        assert_eq!(rules("claude-opus-5").fast_mode, FastMode::Beta);
        assert_eq!(rules("claude-fable-5-2").fast_mode, FastMode::Native);
        assert_eq!(rules("claude-opus-4-8").fast_mode, FastMode::Unsupported);
        assert!(rules("claude-opus-4-8").priority_tier);
        assert!(rules("claude-fable-5").priority_tier);
        assert!(!rules("claude-opus-5").priority_tier);
        assert!(!rules("claude-fable-5-1").priority_tier);
        // Server tool versions.
        assert!(rules("claude-sonnet-4-6").current_server_tools);
        assert!(!rules("claude-haiku-4-5").current_server_tools);
        // Compaction: Opus and Sonnet 4.6 and later, Haiku 5.5, Fable and Mythos.
        for model in [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-opus-4-8",
            "claude-haiku-5-5",
            "claude-fable-5-2",
            "claude-mythos-preview",
        ] {
            assert!(rules(model).compaction, "{model}");
        }
        for model in ["claude-haiku-4-5", "claude-opus-4-5", "claude-sonnet-4-5"] {
            assert!(!rules(model).compaction, "{model}");
        }
        // Server-side refusal fallbacks: classifier models other than Haiku 5.5.
        for model in [
            "claude-opus-5",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5",
            "claude-mythos-5-1",
        ] {
            assert!(rules(model).refusal_fallbacks, "{model}");
        }
        for model in [
            "claude-haiku-5-5",
            "claude-sonnet-5",
            "claude-opus-4-8",
            "claude-sonnet-4-6",
        ] {
            assert!(!rules(model).refusal_fallbacks, "{model}");
        }
    }

    fn plan(
        model: &str,
        policy: connectllm_core::DegradationPolicy,
        reasoning: Option<ReasoningConfig>,
        forced: bool,
    ) -> Result<(ClaudeThinkingPlan, Vec<String>), LlmError> {
        let ctx = CallContext::pinned("anthropic", model).with_degradation(policy);
        let mut warnings = Vec::new();
        plan_claude_thinking(
            &ctx,
            "anthropic",
            model,
            &rules(model),
            reasoning.as_ref(),
            forced,
            None,
            "Anthropic",
            &mut warnings,
        )
        .map(|p| (p, warnings))
    }

    fn effort(effort: ReasoningEffort) -> Option<ReasoningConfig> {
        let mut config = ReasoningConfig::default();
        config.effort = Some(effort);
        Some(config)
    }

    #[test]
    fn no_reasoning_config_sends_no_thinking() {
        use connectllm_core::DegradationPolicy::Strict;
        for model in ["claude-opus-4-8", "claude-opus-5-5", "claude-sonnet-4-6"] {
            let (plan, warnings) = plan(model, Strict, None, false).unwrap();
            assert!(plan.thinking.is_none() && plan.effort.is_none(), "{model}");
            assert!(warnings.is_empty());
        }
        // A forced tool choice turns default thinking off where the model allows it.
        let (forced, _) = plan("claude-opus-5", Strict, None, true).unwrap();
        assert_eq!(forced.thinking, Some(json!({"type": "disabled"})));
    }

    #[test]
    fn effort_none_sends_each_models_off_switch() {
        use connectllm_core::DegradationPolicy::{Strict, WarnAndDrop};
        let off = |model: &str| {
            plan(model, Strict, effort(ReasoningEffort::None), false)
                .unwrap()
                .0
                .thinking
        };
        assert_eq!(off("claude-opus-4-8"), None);
        assert_eq!(off("claude-sonnet-5"), Some(json!({"type": "disabled"})));
        assert_eq!(off("claude-haiku-5-5"), Some(json!({"type": "disabled"})));
        assert_eq!(
            off("claude-sonnet-5-5"),
            Some(json!({"type": "between_tools"}))
        );
        assert!(matches!(
            plan(
                "claude-opus-5-5",
                Strict,
                effort(ReasoningEffort::None),
                false
            ),
            Err(LlmError::UnsupportedCapability { .. })
        ));
        let (lenient, warnings) = plan(
            "claude-opus-5-5",
            WarnAndDrop,
            effort(ReasoningEffort::None),
            false,
        )
        .unwrap();
        assert!(lenient.thinking.is_none());
        assert_eq!(lenient.effort, Some("low"));
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("can't turn thinking off"))
        );
    }

    #[test]
    fn effort_levels_map_to_what_each_model_accepts() {
        use connectllm_core::DegradationPolicy::Strict;
        let (minimal, warnings) = plan(
            "claude-opus-4-8",
            Strict,
            effort(ReasoningEffort::Minimal),
            false,
        )
        .unwrap();
        assert_eq!(minimal.effort, Some("low"));
        assert!(warnings.iter().any(|w| w.contains("minimal")));
        let (xhigh, warnings) = plan(
            "claude-opus-4-6",
            Strict,
            effort(ReasoningEffort::XHigh),
            false,
        )
        .unwrap();
        assert_eq!(xhigh.thinking, Some(json!({"type": "adaptive"})));
        assert_eq!(xhigh.effort, Some("high"));
        assert!(warnings.iter().any(|w| w.contains("xhigh")));
        let (budget, _) = plan(
            "claude-haiku-4-5",
            Strict,
            effort(ReasoningEffort::Medium),
            false,
        )
        .unwrap();
        assert_eq!(budget.thinking.unwrap()["budget_tokens"], 8192);
        assert!(budget.effort.is_none());
    }

    #[test]
    fn include_thoughts_sets_thinking_display_on_4_7_and_later() {
        use connectllm_core::DegradationPolicy::Strict;
        let with_thoughts = |model: &str, include: bool| {
            let mut config = ReasoningConfig::default();
            config.effort = Some(ReasoningEffort::High);
            config.include_thoughts = Some(include);
            plan(model, Strict, Some(config), false).unwrap().0.thinking
        };
        assert_eq!(
            with_thoughts("claude-opus-4-7", true),
            Some(json!({"type": "adaptive", "display": "summarized"}))
        );
        assert_eq!(
            with_thoughts("claude-fable-5-2", false),
            Some(json!({"type": "adaptive", "display": "omitted"}))
        );
        // Claude 4.6 already summarizes by default and isn't sent the field.
        assert_eq!(
            with_thoughts("claude-sonnet-4-6", true),
            Some(json!({"type": "adaptive"}))
        );
    }
}
