//! Mid-conversation tool changes ([`ContentBlock::ToolAddition`], [`ContentBlock::ToolRemoval`])
//! and deferred tools ([`ToolDefinition::defer_loading`]) for the protocols that have no such
//! thing. Only Anthropic Messages sends them as they are.

use connectllm_core::{
    CallContext, ChatRequest, ContentBlock, DegradationPolicy, LlmError, Message, Role,
    ToolDefinition, ToolOffer, ToolReference,
};
use serde_json::Value;

/// Whether `block` changes the tool list mid-conversation.
pub(crate) fn is_tool_change(block: &ContentBlock) -> bool {
    matches!(
        block,
        ContentBlock::ToolAddition { .. } | ContentBlock::ToolRemoval { .. }
    )
}

/// Whether `msg` holds a tool change.
pub(crate) fn has_tool_change(msg: &Message) -> bool {
    msg.content.iter().any(is_tool_change)
}

/// The tool definition a `definition` object of a tool addition describes, when it is a plain
/// custom tool with fields a [`ToolDefinition`] holds.
pub(crate) fn plain_definition(raw: &Value) -> Option<ToolDefinition> {
    let obj = raw.as_object()?;
    if obj.get("type").is_some_and(|t| t != "custom") {
        return None;
    }
    let name = obj.get("name")?.as_str()?;
    let schema = obj.get("input_schema")?.clone();
    let mut tool = ToolDefinition::new(name, schema);
    tool.description = obj
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_string);
    tool.strict = obj.get("strict").and_then(Value::as_bool).unwrap_or(false);
    tool.defer_loading = obj
        .get("defer_loading")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Some(tool)
}

/// For a protocol that cannot change tools in the middle of a conversation or defer loading
/// a tool: `req` with the tool changes folded into its tool list and `defer_loading` cleared,
/// or `None` when it has neither.
///
/// The tool list the request ends with is what the model gets from the first turn on.
/// Added tools join the list, removed tools leave it, and an offer of a declared tool
/// changes nothing, because every declared tool is available. MCP references and definitions
/// that are not plain function tools are dropped. Each of these is recorded in `warnings`;
/// under [`DegradationPolicy::Strict`] the request fails instead.
pub(crate) fn fold_tool_changes(
    ctx: &CallContext,
    endpoint: &str,
    protocol: &str,
    req: &ChatRequest,
    warnings: &mut Vec<String>,
) -> Result<Option<ChatRequest>, LlmError> {
    let changes = req.messages.iter().any(has_tool_change);
    let deferred = req.tools.iter().any(|t| t.defer_loading);
    if !changes && !deferred {
        return Ok(None);
    }
    let strict = |what: &str| {
        if matches!(ctx.degradation, DegradationPolicy::Strict) {
            Err(LlmError::unsupported(
                what.to_string(),
                endpoint.to_string(),
                req.model.clone(),
            ))
        } else {
            Ok(())
        }
    };
    if changes {
        strict("mid-conversation tool changes")?;
        warnings.push(format!(
            "{protocol} cannot change tools in the middle of a conversation; folded the tool changes into the tool list"
        ));
    }
    if deferred {
        strict("tool defer_loading")?;
        warnings.push(format!(
            "{protocol} cannot defer loading a tool; sent deferred tools as ordinary tools"
        ));
    }

    let mut out = req.clone();
    for tool in &mut out.tools {
        tool.defer_loading = false;
    }
    let mut messages = Vec::with_capacity(out.messages.len());
    for mut msg in std::mem::take(&mut out.messages) {
        if !has_tool_change(&msg) {
            messages.push(msg);
            continue;
        }
        for block in std::mem::take(&mut msg.content) {
            match block {
                ContentBlock::ToolAddition { tool } => match tool {
                    ToolOffer::Reference { .. } => {}
                    ToolOffer::Definition { mut definition } => {
                        definition.defer_loading = false;
                        add_tool(&mut out.tools, definition);
                    }
                    ToolOffer::Raw { definition } => match plain_definition(&definition) {
                        Some(tool) => add_tool(&mut out.tools, tool),
                        None => warnings.push(format!(
                            "{protocol} cannot use a tool defined as `{}`; dropped it",
                            definition
                                .get("type")
                                .and_then(Value::as_str)
                                .unwrap_or("a custom definition")
                        )),
                    },
                    other => warnings.push(format!(
                        "{protocol} does not know a tool offer ({other:?}); dropped it"
                    )),
                },
                ContentBlock::ToolRemoval { tool } => match tool {
                    ToolReference::Tool { name } => out.tools.retain(|t| t.name != name),
                    other => warnings.push(format!(
                        "{protocol} has no MCP connector; ignored the removal of `{}`",
                        other.to_wire()
                    )),
                },
                block => msg.content.push(block),
            }
        }
        // A message that held only tool changes has nothing left to say.
        if !msg.content.is_empty() || msg.role != Role::System {
            messages.push(msg);
        }
    }
    out.messages = messages;
    Ok(Some(out))
}

fn add_tool(tools: &mut Vec<ToolDefinition>, tool: ToolDefinition) {
    match tools.iter_mut().find(|t| t.name == tool.name) {
        Some(slot) => *slot = tool,
        None => tools.push(tool),
    }
}

/// For a protocol or model that takes no system message in the middle of a conversation: `req`
/// with each in-place system message (see [`Message::is_in_place_system`]) sent as a user
/// message at the same position, or `None` when there is none.
///
/// The text stays where it is, so the prefix of everything already sent is unchanged; it is
/// not moved into the system prompt. A turn-scoped message (`clear_at: next_user_message`)
/// stays for the rest of the conversation, because nothing clears a user message. Each message
/// adds a warning to `warnings`; under [`DegradationPolicy::Strict`] the request fails instead.
#[cfg(any(
    feature = "anthropic",
    feature = "bedrock",
    feature = "gemini",
    feature = "gemini-interactions",
    feature = "local"
))]
pub(crate) fn in_place_system_as_user(
    ctx: &CallContext,
    endpoint: &str,
    protocol: &str,
    req: &ChatRequest,
    warnings: &mut Vec<String>,
) -> Result<Option<ChatRequest>, LlmError> {
    if !req.messages.iter().any(Message::is_in_place_system) {
        return Ok(None);
    }
    if matches!(ctx.degradation, DegradationPolicy::Strict) {
        return Err(LlmError::unsupported(
            "mid-conversation system messages",
            endpoint.to_string(),
            req.model.clone(),
        ));
    }
    let mut out = req.clone();
    let mut messages = Vec::with_capacity(out.messages.len());
    for mut msg in std::mem::take(&mut out.messages) {
        if !msg.is_in_place_system() {
            messages.push(msg);
            continue;
        }
        let turn_scoped = msg.clear_at == Some(connectllm_core::ClearAt::NextUserMessage);
        msg.content
            .retain(|b| matches!(b, ContentBlock::Text { .. }));
        if msg.content.is_empty() {
            continue;
        }
        msg.role = Role::User;
        msg.clear_at = None;
        warnings.push(format!(
            "{protocol} takes no mid-conversation system message; sent it as a user message in place{}",
            if turn_scoped {
                ", where the next user message does not clear it"
            } else {
                ""
            }
        ));
        messages.push(msg);
    }
    out.messages = messages;
    Ok(Some(out))
}

/// Notes in `warnings` that a turn-scoped system message stays for the rest of the
/// conversation on a protocol that keeps system messages in place but cannot clear them.
#[cfg(any(feature = "openai", feature = "local"))]
pub(crate) fn note_uncleared_reminders(
    protocol: &str,
    req: &ChatRequest,
    warnings: &mut Vec<String>,
) {
    if req.messages.iter().any(|m| {
        m.is_in_place_system() && m.clear_at == Some(connectllm_core::ClearAt::NextUserMessage)
    }) {
        warnings.push(format!(
            "{protocol} cannot clear a turn-scoped system message; it stays for the rest of the conversation"
        ));
    }
}
