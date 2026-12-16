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
