//! Anthropic context management and server-side refusal fallbacks on the Messages wire:
//! `context_management` edits (compaction at a threshold, tool-result and thinking clearing),
//! on-demand compaction (`compaction`), `fallbacks`, the beta flags they need, the blocks a
//! declined model left before a fallback, and what the response reports back.

use crate::protocols::claude::{ClaudeRules, degrade, plan_claude_thinking};
use crate::protocols::unknown_input;
use connectllm_core::{
    AppliedContextEdit, CallContext, ChatRequest, ContentBlock, ContextEdit, ContextTrigger,
    LlmError, RefusalFallbacks, ThinkingKeep, Usage,
};
use serde_json::{Map, Value, json};
use std::collections::HashSet;

/// Beta flag for context editing (`clear_tool_uses_20250919`, `clear_thinking_20251015`).
pub(crate) const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";
/// Beta flag for compaction at a token threshold (`compact_20260112`).
pub(crate) const THRESHOLD_COMPACTION_BETA: &str = "compact-2026-01-12";
/// Beta flag for on-demand compaction (`compaction`) and for every request carrying a signed
/// compaction block.
pub(crate) const ON_DEMAND_COMPACTION_BETA: &str = "compact-2026-09-04";
/// Beta flag for server-side refusal fallbacks; the one that takes both `"default"` and a list.
pub(crate) const REFUSAL_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

/// The least `trigger` Anthropic accepts for `compact_20260112`.
const MIN_COMPACTION_TRIGGER: u32 = 50_000;
/// The most models a `fallbacks` list may name.
const MAX_FALLBACKS: usize = 3;

const PROVIDER: &str = "Anthropic";

/// The beta flags `req` needs for context management and fallbacks on `rules`' model. Features
/// a known model can't take are dropped from the body (or fail), so they add no flag.
pub(crate) fn context_betas(req: &ChatRequest) -> Vec<&'static str> {
    let rules = ClaudeRules::for_model(&req.model);
    let compaction = rules.is_none_or(|r| r.compaction);
    let mut out = Vec::new();
    if req.compaction.is_some() {
        if compaction {
            out.push(ON_DEMAND_COMPACTION_BETA);
        }
    } else {
        for edit in &req.context_edits {
            match edit {
                ContextEdit::Compact { .. } if compaction => out.push(THRESHOLD_COMPACTION_BETA),
                ContextEdit::ClearToolUses { .. } | ContextEdit::ClearThinking { .. } => {
                    out.push(CONTEXT_MANAGEMENT_BETA);
                }
                ContextEdit::Provider { provider, spec } if provider == "anthropic" => {
                    match spec.get("type").and_then(Value::as_str) {
                        Some(t) if t.starts_with("compact_") => {
                            out.push(THRESHOLD_COMPACTION_BETA);
                        }
                        Some(t) if t.starts_with("clear_") => out.push(CONTEXT_MANAGEMENT_BETA),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    // A compaction block sent back needs its beta whatever this request asks for: a signed
    // block came from on-demand compaction, an unsigned one from a threshold.
    for item in anthropic_blocks(req).filter(|b| block_type(b) == Some("compaction")) {
        let signed = item
            .get("signature")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        out.push(if signed {
            ON_DEMAND_COMPACTION_BETA
        } else {
            THRESHOLD_COMPACTION_BETA
        });
    }
    if req.refusal_fallbacks.is_some() && rules.is_none_or(|r| r.refusal_fallbacks) {
        out.push(REFUSAL_FALLBACK_BETA);
    }
    out
}

/// The Anthropic opaque blocks in `req`'s messages.
fn anthropic_blocks(req: &ChatRequest) -> impl Iterator<Item = &Value> {
    req.messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|b| match b {
            ContentBlock::Opaque { provider, item } if provider == "anthropic" => Some(item),
            _ => None,
        })
}

fn block_type(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

/// Adds `context_management` or, for a request for a summary, `compaction` to `body`.
///
/// A request for a summary leaves out the fields the API rejects on one (`context_management`,
/// `stop_sequences`, `output_config.format` and a forced `tool_choice`), as the SDK tool
/// runners do, noting each in `warnings`. On a model without compaction it fails whatever the
/// policy, since a reply is not a summary.
pub(crate) fn encode_context_management(
    ctx: &CallContext,
    endpoint: &str,
    req: &ChatRequest,
    rules: &ClaudeRules,
    known_model: bool,
    body: &mut Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    let model = req.model.as_str();
    if let Some(compaction) = &req.compaction {
        if known_model && !rules.compaction {
            return Err(LlmError::unsupported(
                format!("on-demand compaction on {model}"),
                endpoint,
                model,
            ));
        }
        let mut spec = json!({ "type": "summarize" });
        if let Some(instructions) = &compaction.instructions {
            spec["instructions"] = Value::String(instructions.clone());
        }
        body.insert("compaction".into(), spec);
        if !req.context_edits.is_empty() {
            warnings.push(
                "Anthropic compaction requests can't carry context_management; context edits not sent"
                    .into(),
            );
        }
        if body.remove("stop_sequences").is_some() {
            warnings.push("Anthropic compaction requests reject stop_sequences; dropped".into());
        }
        if let Some(Value::Object(output)) = body.get_mut("output_config")
            && output.remove("format").is_some()
        {
            warnings
                .push("Anthropic compaction requests reject output_config.format; dropped".into());
            if output.is_empty() {
                body.remove("output_config");
            }
        }
        if body
            .get("tool_choice")
            .and_then(|c| c.get("type"))
            .and_then(Value::as_str)
            .is_some_and(|t| t == "any" || t == "tool")
        {
            body.remove("tool_choice");
            warnings
                .push("Anthropic compaction requests reject a forced tool_choice; dropped".into());
        }
        return Ok(());
    }

    // `clear_thinking_20251015` must come first.
    let (thinking, others): (Vec<&ContextEdit>, Vec<&ContextEdit>) = req
        .context_edits
        .iter()
        .partition(|e| matches!(e, ContextEdit::ClearThinking { .. }));
    let mut edits = Vec::with_capacity(req.context_edits.len());
    for edit in thinking.into_iter().chain(others) {
        if let Some(encoded) =
            encode_edit(ctx, endpoint, model, rules, known_model, edit, warnings)?
        {
            edits.push(encoded);
        }
    }
    if !edits.is_empty() {
        body.insert("context_management".into(), json!({ "edits": edits }));
    }
    Ok(())
}

fn encode_edit(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    rules: &ClaudeRules,
    known_model: bool,
    edit: &ContextEdit,
    warnings: &mut Vec<String>,
) -> Result<Option<Value>, LlmError> {
    let tokens = |value: u32| json!({ "type": "input_tokens", "value": value });
    Ok(Some(match edit {
        ContextEdit::Compact {
            trigger_input_tokens,
            instructions,
            pause_after_compaction,
        } => {
            if known_model && !rules.compaction {
                degrade(
                    ctx,
                    endpoint,
                    model,
                    format!("compaction on {model}"),
                    format!("{PROVIDER} `{model}` has no server-side compaction; edit dropped"),
                    warnings,
                )?;
                return Ok(None);
            }
            let mut out = json!({ "type": "compact_20260112" });
            if let Some(trigger) = *trigger_input_tokens {
                let trigger = if trigger < MIN_COMPACTION_TRIGGER {
                    degrade(
                        ctx,
                        endpoint,
                        model,
                        format!("a compaction trigger below {MIN_COMPACTION_TRIGGER} tokens"),
                        format!(
                            "{PROVIDER} compaction triggers at {MIN_COMPACTION_TRIGGER} input tokens at the least; raised {trigger} to {MIN_COMPACTION_TRIGGER}"
                        ),
                        warnings,
                    )?;
                    MIN_COMPACTION_TRIGGER
                } else {
                    trigger
                };
                out["trigger"] = tokens(trigger);
            }
            if let Some(instructions) = instructions {
                out["instructions"] = Value::String(instructions.clone());
            }
            if *pause_after_compaction {
                out["pause_after_compaction"] = Value::Bool(true);
            }
            out
        }
        ContextEdit::ClearToolUses {
            trigger,
            keep_tool_uses,
            clear_at_least_input_tokens,
            exclude_tools,
            clear_tool_inputs,
        } => {
            let mut out = json!({ "type": "clear_tool_uses_20250919" });
            if let Some(trigger) = trigger {
                out["trigger"] = encode_trigger(trigger, endpoint, model)?;
            }
            if let Some(keep) = keep_tool_uses {
                out["keep"] = json!({ "type": "tool_uses", "value": keep });
            }
            if let Some(least) = *clear_at_least_input_tokens {
                out["clear_at_least"] = tokens(least);
            }
            if !exclude_tools.is_empty() {
                out["exclude_tools"] = json!(exclude_tools);
            }
            if *clear_tool_inputs {
                out["clear_tool_inputs"] = Value::Bool(true);
            }
            out
        }
        ContextEdit::ClearThinking { keep } => {
            let mut out = json!({ "type": "clear_thinking_20251015" });
            match keep {
                Some(ThinkingKeep::Turns(n)) => {
                    out["keep"] = json!({ "type": "thinking_turns", "value": n });
                }
                Some(ThinkingKeep::All) => out["keep"] = json!("all"),
                None => {}
                Some(_) => return Err(unknown_input("thinking keep", endpoint, model)),
            }
            out
        }
        ContextEdit::Provider { provider, spec } if provider == "anthropic" => spec.clone(),
        ContextEdit::Provider { provider, .. } => {
            degrade(
                ctx,
                endpoint,
                model,
                format!("a `{provider}` context edit"),
                format!("{PROVIDER} can't apply a `{provider}` context edit; dropped"),
                warnings,
            )?;
            return Ok(None);
        }
        _ => return Err(unknown_input("context edit", endpoint, model)),
    }))
}

fn encode_trigger(
    trigger: &ContextTrigger,
    endpoint: &str,
    model: &str,
) -> Result<Value, LlmError> {
    Ok(match trigger {
        ContextTrigger::InputTokens(n) => json!({ "type": "input_tokens", "value": n }),
        ContextTrigger::ToolUses(n) => json!({ "type": "tool_uses", "value": n }),
        _ => return Err(unknown_input("context edit trigger", endpoint, model)),
    })
}

/// Adds `fallbacks` to `body`. Each entry's reasoning is planned with that model's own rules.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_refusal_fallbacks(
    ctx: &CallContext,
    endpoint: &str,
    req: &ChatRequest,
    rules: &ClaudeRules,
    known_model: bool,
    forced_tool_choice: bool,
    body: &mut Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    let Some(fallbacks) = &req.refusal_fallbacks else {
        return Ok(());
    };
    let model = req.model.as_str();
    if known_model && !rules.refusal_fallbacks {
        degrade(
            ctx,
            endpoint,
            model,
            format!("server-side refusal fallbacks on {model}"),
            format!("{PROVIDER} `{model}` has no server-side refusal fallback; fallbacks dropped"),
            warnings,
        )?;
        return Ok(());
    }
    let value = match fallbacks {
        RefusalFallbacks::Default => json!("default"),
        RefusalFallbacks::Models(models) => {
            if models.is_empty() || models.len() > MAX_FALLBACKS {
                return Err(LlmError::invalid_request(format!(
                    "{PROVIDER} takes 1 to {MAX_FALLBACKS} fallback models, not {}",
                    models.len()
                )));
            }
            let mut entries = Vec::with_capacity(models.len());
            for fallback in models {
                let mut entry = json!({ "model": fallback.model });
                let mut max_tokens = fallback.max_output_tokens;
                if let Some(reasoning) = &fallback.reasoning {
                    let plan = plan_claude_thinking(
                        ctx,
                        endpoint,
                        &fallback.model,
                        &ClaudeRules::for_model_or_legacy(&fallback.model),
                        Some(reasoning),
                        forced_tool_choice,
                        fallback.max_output_tokens.or(req.max_output_tokens),
                        PROVIDER,
                        warnings,
                    )?;
                    if let Some(thinking) = plan.thinking {
                        entry["thinking"] = thinking;
                    }
                    if let Some(effort) = plan.effort {
                        entry["output_config"] = json!({ "effort": effort });
                    }
                    max_tokens = plan.max_tokens.or(max_tokens);
                }
                if let Some(max_tokens) = max_tokens {
                    entry["max_tokens"] = json!(max_tokens);
                }
                if let Some(speed) = &fallback.speed {
                    entry["speed"] = Value::String(speed.clone());
                }
                entries.push(entry);
            }
            Value::Array(entries)
        }
        _ => return Err(unknown_input("refusal fallbacks", endpoint, model)),
    };
    body.insert("fallbacks".into(), value);
    Ok(())
}

/// Leaves out what a declined model produced before the last `fallback` block of each
/// assistant turn, as the API requires when the turn is sent back: thinking, client tool calls,
/// `connector_text` and server tool calls without their result. The `fallback` blocks stay
/// where they are, and tool results answering a dropped call are removed from the next turn.
pub(crate) fn drop_blocks_before_fallback(messages: &mut Vec<Value>, warnings: &mut Vec<String>) {
    let mut dropped_calls: HashSet<String> = HashSet::new();
    let mut dropped = 0usize;
    for message in messages.iter_mut() {
        let is_user = message.get("role").and_then(Value::as_str) == Some("user");
        let is_assistant = message.get("role").and_then(Value::as_str) == Some("assistant");
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        if is_user && !dropped_calls.is_empty() {
            let before = blocks.len();
            blocks.retain(|b| {
                block_type(b) != Some("tool_result")
                    || b.get("tool_use_id")
                        .and_then(Value::as_str)
                        .is_none_or(|id| !dropped_calls.contains(id))
            });
            dropped += before - blocks.len();
            continue;
        }
        if !is_assistant {
            continue;
        }
        let Some(boundary) = blocks
            .iter()
            .rposition(|b| block_type(b) == Some("fallback"))
        else {
            continue;
        };
        let answered: HashSet<String> = blocks
            .iter()
            .filter(|b| block_type(b).is_some_and(|t| t.ends_with("_tool_result")))
            .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
            .map(str::to_string)
            .collect();
        let mut index = 0;
        blocks.retain(|b| {
            let keep = index >= boundary
                || match block_type(b) {
                    Some("thinking" | "redacted_thinking" | "connector_text") => false,
                    Some("tool_use") => {
                        if let Some(id) = b.get("id").and_then(Value::as_str) {
                            dropped_calls.insert(id.to_string());
                        }
                        false
                    }
                    Some("server_tool_use") => b
                        .get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| answered.contains(id)),
                    _ => true,
                };
            index += 1;
            if !keep {
                dropped += 1;
            }
            keep
        });
    }
    // A user turn left empty would be rejected.
    messages.retain(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_none_or(|c| !c.is_empty())
    });
    if dropped > 0 {
        warnings.push(format!(
            "{PROVIDER} rejects what a declined model produced before a fallback; left out {dropped} block(s)"
        ));
    }
}

/// The `context_management.applied_edits` of a response or `message_delta` event.
pub(crate) fn applied_edits(value: &Value) -> Vec<AppliedContextEdit> {
    let count = |edit: &Value, key: &str| edit.get(key).and_then(Value::as_u64);
    value
        .get("context_management")
        .and_then(|c| c.get("applied_edits"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|edit| {
            let mut applied = AppliedContextEdit::new(
                block_type(edit)?,
                count(edit, "cleared_input_tokens").unwrap_or(0),
            );
            applied.cleared_tool_uses = count(edit, "cleared_tool_uses");
            applied.cleared_thinking_turns = count(edit, "cleared_thinking_turns");
            Some(applied)
        })
        .collect()
}

/// The model of the `fallback_message` iteration, when a fallback model served the response.
pub(crate) fn fallback_model(usage: &Usage) -> Option<Option<&str>> {
    usage
        .iterations
        .iter()
        .find(|it| it.kind == "fallback_message")
        .map(|it| it.model.as_deref())
}
