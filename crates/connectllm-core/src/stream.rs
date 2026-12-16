use crate::{
    ChatResponse, Citation, ContentBlock, FinishReason, LlmError, Message, OpaqueToken,
    ReasoningBlock, ResponseMeta, Role, TokenLogProb, Usage,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

// `MessageEnd` carries the full usage and response metadata once per stream; boxing it would
// change the public variant shape for no measurable gain.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamEvent {
    MessageStart {
        endpoint: String,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_request_id: Option<String>,
    },
    ReasoningDelta {
        block_index: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text_delta: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary_delta: Option<String>,
        /// The summary part `summary_delta` extends, counted from 0 (OpenAI Responses
        /// `summary_index`). Deltas with different indices go to different parts of
        /// [`ReasoningBlock::summary`]; an empty delta opens a part. 0 for providers without
        /// summary parts.
        #[serde(default, skip_serializing_if = "is_zero")]
        summary_index: usize,
    },
    ReasoningSignature {
        block_index: usize,
        signature: OpaqueToken,
        #[serde(default)]
        redacted: bool,
    },
    /// A reasoning block opens at `block_index`, before any of its deltas or its signature.
    ///
    /// Sent by adapters whose provider names the reasoning item when it starts (OpenAI
    /// Responses `output_item.added`), so a consumer that re-streams the reasoning can give it
    /// its final id from the first event. The same id arrives again as
    /// [`OpaqueToken::item_id`] on the block's [`ReasoningSignature`](Self::ReasoningSignature).
    /// [`StreamAccumulator`] ignores it.
    ReasoningStart {
        block_index: usize,
        /// The provider's id for the reasoning item (an OpenAI `rs_…` id), when it has one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        item_id: Option<String>,
    },
    TextDelta {
        block_index: usize,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        logprob: Option<TokenLogProb>,
    },
    ToolUseStart {
        block_index: usize,
        id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_item_id: Option<String>,
    },
    ToolUseInputDelta {
        block_index: usize,
        partial_json: String,
    },
    ToolUseEnd {
        block_index: usize,
    },
    BuiltInToolEvent {
        tool_name: String,
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        payload: Option<Value>,
    },
    Citation {
        block_index: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        span: Option<(usize, usize)>,
        /// The whole citation, when the protocol's citations are carried in the IR (Anthropic
        /// `citations_delta`). [`StreamAccumulator`] adds it to the text block's `citations`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        citation: Option<Citation>,
    },
    /// Provider fields of the block at `block_index` that the IR does not model, sent once
    /// when the block opens, before its deltas. [`StreamAccumulator`] puts them in the
    /// `extra` of the text block or tool call at that index (Anthropic `caller`).
    BlockExtra {
        block_index: usize,
        extra: Map<String, Value>,
    },
    /// The fields of the provider's output item that holds the text at `block_index`, other
    /// than its content (OpenAI Responses `message` `id`, `status`, `phase`). Sent when the
    /// item opens and again when it is done; [`StreamAccumulator`] merges them, the later
    /// value winning, into the text block's `provider_item`.
    TextItem {
        block_index: usize,
        item: Map<String, Value>,
    },
    UsageUpdate {
        usage: Usage,
    },
    /// A complete server-side context compaction item (OpenAI Responses `compaction`).
    Compaction {
        block_index: usize,
        token: OpaqueToken,
    },
    /// A complete provider-native block delivered at once, such as a server tool call or
    /// result. [`StreamAccumulator`] folds it into a [`ContentBlock::Opaque`] at
    /// `block_index`.
    OpaqueBlock {
        /// Position of the block in the response content.
        block_index: usize,
        /// The protocol that produced it, named as in [`OpaqueToken::protocol`].
        provider: String,
        /// The block exactly as received.
        item: Value,
    },
    MessageEnd {
        finish_reason: FinishReason,
        usage: Usage,
        meta: ResponseMeta,
    },
}

#[derive(Debug)]
enum PartialBlock {
    Text(String),
    Reasoning {
        text: String,
        summary: Vec<String>,
        signature: Option<OpaqueToken>,
        redacted: bool,
    },
    ToolUse {
        id: String,
        name: String,
        provider_item_id: Option<String>,
        partial_json: String,
    },
    Compaction(OpaqueToken),
    Opaque {
        provider: String,
        item: Value,
    },
}

impl PartialBlock {
    fn empty_reasoning(redacted: bool) -> Self {
        Self::Reasoning {
            text: String::new(),
            summary: Vec::new(),
            signature: None,
            redacted,
        }
    }
}

/// Folds an ordered stream of [`StreamEvent`]s into a complete [`ChatResponse`].
///
/// Blocks are keyed by `block_index`. A delta whose kind differs from the block already open
/// at that index starts a new block at the same index instead of being dropped, and tool
/// argument deltas that arrive before their `ToolUseStart` are buffered until it arrives.
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    blocks: BTreeMap<usize, Vec<PartialBlock>>,
    pending_tool_json: BTreeMap<usize, String>,
    /// Citations and extra fields by block index, applied to the block when the response is built.
    citations: BTreeMap<usize, Vec<Citation>>,
    extras: BTreeMap<usize, Map<String, Value>>,
    /// Output item fields by block index, applied to the text blocks there.
    text_items: BTreeMap<usize, Map<String, Value>>,
    auxiliary: Vec<StreamEvent>,
    logprobs: Vec<TokenLogProb>,
    usage: Usage,
    finish_reason: FinishReason,
    meta: ResponseMeta,
}

impl StreamAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the most recent block at `index` if `matches` accepts it, otherwise opens a new
    /// block built by `make`.
    fn block_mut(
        &mut self,
        index: usize,
        matches: impl Fn(&PartialBlock) -> bool,
        make: impl FnOnce() -> PartialBlock,
    ) -> &mut PartialBlock {
        let slot = self.blocks.entry(index).or_default();
        if !slot.last().is_some_and(&matches) {
            slot.push(make());
        }
        let last = slot.len() - 1;
        &mut slot[last]
    }

    pub fn push(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::MessageStart {
                endpoint,
                model,
                provider_request_id,
            } => {
                self.meta.resolved_endpoint = endpoint.clone();
                self.meta.resolved_model = model.clone();
                if provider_request_id.is_some() {
                    self.meta.provider_request_id = provider_request_id.clone();
                }
            }
            StreamEvent::ReasoningDelta {
                block_index,
                text_delta,
                summary_delta,
                summary_index,
            } => {
                let block = self.block_mut(
                    *block_index,
                    |b| matches!(b, PartialBlock::Reasoning { .. }),
                    || PartialBlock::empty_reasoning(false),
                );
                if let PartialBlock::Reasoning { text, summary, .. } = block {
                    if let Some(d) = text_delta {
                        text.push_str(d);
                    }
                    if let Some(d) = summary_delta {
                        if summary.len() <= *summary_index {
                            summary.resize(*summary_index + 1, String::new());
                        }
                        summary[*summary_index].push_str(d);
                    }
                }
            }
            StreamEvent::ReasoningSignature {
                block_index,
                signature,
                redacted,
            } => {
                let block = self.block_mut(
                    *block_index,
                    |b| matches!(b, PartialBlock::Reasoning { .. }),
                    || PartialBlock::empty_reasoning(*redacted),
                );
                if let PartialBlock::Reasoning {
                    signature: sig_slot,
                    redacted: red_slot,
                    ..
                } = block
                {
                    match sig_slot {
                        Some(existing)
                            if !*redacted
                                && !*red_slot
                                && existing.protocol == signature.protocol =>
                        {
                            existing.value.push_str(&signature.value);
                        }
                        _ => {
                            *sig_slot = Some(signature.clone());
                        }
                    }
                    *red_slot |= *redacted;
                }
            }
            StreamEvent::TextDelta {
                block_index,
                text,
                logprob,
            } => {
                let block = self.block_mut(
                    *block_index,
                    |b| matches!(b, PartialBlock::Text(_)),
                    || PartialBlock::Text(String::new()),
                );
                if let PartialBlock::Text(buf) = block {
                    buf.push_str(text);
                }
                if let Some(lp) = logprob {
                    self.logprobs.push(lp.clone());
                }
            }
            StreamEvent::ToolUseStart {
                block_index,
                id,
                name,
                provider_item_id,
            } => {
                let early_json = self
                    .pending_tool_json
                    .remove(block_index)
                    .unwrap_or_default();
                let block = self.block_mut(
                    *block_index,
                    |b| matches!(b, PartialBlock::ToolUse { id: open_id, .. } if open_id == id),
                    || PartialBlock::ToolUse {
                        id: id.clone(),
                        name: String::new(),
                        provider_item_id: None,
                        partial_json: String::new(),
                    },
                );
                if let PartialBlock::ToolUse {
                    name: name_slot,
                    provider_item_id: item_slot,
                    partial_json,
                    ..
                } = block
                {
                    if name_slot.is_empty() {
                        name_slot.clone_from(name);
                    }
                    if provider_item_id.is_some() {
                        item_slot.clone_from(provider_item_id);
                    }
                    partial_json.insert_str(0, &early_json);
                }
            }
            StreamEvent::ToolUseInputDelta {
                block_index,
                partial_json,
            } => {
                let open_tool = self
                    .blocks
                    .get_mut(block_index)
                    .and_then(|slot| slot.last_mut())
                    .filter(|b| matches!(b, PartialBlock::ToolUse { .. }));
                match open_tool {
                    Some(PartialBlock::ToolUse {
                        partial_json: buf, ..
                    }) => buf.push_str(partial_json),
                    _ => self
                        .pending_tool_json
                        .entry(*block_index)
                        .or_default()
                        .push_str(partial_json),
                }
            }
            StreamEvent::ToolUseEnd { .. } | StreamEvent::ReasoningStart { .. } => {}
            StreamEvent::Citation {
                block_index,
                citation: Some(citation),
                ..
            } => self
                .citations
                .entry(*block_index)
                .or_default()
                .push(citation.clone()),
            StreamEvent::BlockExtra { block_index, extra } => {
                self.extras
                    .entry(*block_index)
                    .or_default()
                    .extend(extra.clone());
            }
            StreamEvent::TextItem { block_index, item } => {
                self.text_items
                    .entry(*block_index)
                    .or_default()
                    .extend(item.clone());
            }
            StreamEvent::BuiltInToolEvent { .. } | StreamEvent::Citation { .. } => {
                self.auxiliary.push(event.clone())
            }
            StreamEvent::UsageUpdate { usage } => {
                self.usage = usage.clone();
            }
            StreamEvent::Compaction { block_index, token } => {
                // A compaction item arrives whole, so it always opens its own block.
                self.blocks
                    .entry(*block_index)
                    .or_default()
                    .push(PartialBlock::Compaction(token.clone()));
            }
            StreamEvent::OpaqueBlock {
                block_index,
                provider,
                item,
            } => {
                // Like compaction, an opaque block arrives whole and opens its own block.
                self.blocks
                    .entry(*block_index)
                    .or_default()
                    .push(PartialBlock::Opaque {
                        provider: provider.clone(),
                        item: item.clone(),
                    });
            }
            StreamEvent::MessageEnd {
                finish_reason,
                usage,
                meta,
            } => {
                self.finish_reason = *finish_reason;
                self.usage = usage.clone();
                self.meta = meta.clone();
            }
        }
    }

    /// Builds the response. Tool arguments that are not valid JSON (for example a call cut off
    /// by `max_output_tokens`) are kept verbatim as `Value::String`, the same convention the
    /// unary adapters use, so nothing is lost; use [`Self::try_finish`] to reject them instead.
    /// Argument deltas whose `ToolUseStart` never arrived become a tool call with an empty id
    /// and name.
    pub fn finish(self) -> ChatResponse {
        self.build().0
    }

    /// Like [`Self::finish`], but returns `LlmError::InvalidRequest` naming the first tool call
    /// whose accumulated arguments are not valid JSON or whose `ToolUseStart` never arrived.
    pub fn try_finish(self) -> Result<ChatResponse, LlmError> {
        let (response, problem) = self.build();
        match problem {
            None => Ok(response),
            Some(message) => Err(LlmError::invalid_request(message)),
        }
    }

    fn build(mut self) -> (ChatResponse, Option<String>) {
        for (index, partial_json) in std::mem::take(&mut self.pending_tool_json) {
            self.blocks
                .entry(index)
                .or_default()
                .push(PartialBlock::ToolUse {
                    id: String::new(),
                    name: String::new(),
                    provider_item_id: None,
                    partial_json,
                });
        }

        let mut problem = None;
        let mut content = Vec::with_capacity(self.blocks.len());
        let mut citations = self.citations;
        let mut extras = self.extras;
        for (index, block) in self
            .blocks
            .into_iter()
            .flat_map(|(index, slot)| slot.into_iter().map(move |block| (index, block)))
        {
            match block {
                PartialBlock::Text(text) => {
                    let mut block = ContentBlock::text(text);
                    if let ContentBlock::Text {
                        citations: slot_citations,
                        extra: slot_extra,
                        provider_item,
                        ..
                    } = &mut block
                    {
                        *slot_citations = citations.remove(&index).unwrap_or_default();
                        *slot_extra = extras.remove(&index).unwrap_or_default();
                        *provider_item = self.text_items.get(&index).cloned().unwrap_or_default();
                    }
                    content.push(block);
                }
                PartialBlock::Reasoning {
                    text,
                    summary,
                    signature,
                    redacted,
                } => content.push(ContentBlock::Reasoning(ReasoningBlock {
                    text: if text.is_empty() { None } else { Some(text) },
                    summary,
                    signature,
                    redacted,
                })),
                PartialBlock::ToolUse {
                    id,
                    name,
                    provider_item_id,
                    partial_json,
                } => {
                    if id.is_empty() && name.is_empty() && problem.is_none() {
                        problem = Some(
                            "tool call arguments arrived without a ToolUseStart event".to_string(),
                        );
                    }
                    let input = if partial_json.trim().is_empty() {
                        Value::Object(Default::default())
                    } else {
                        match serde_json::from_str(&partial_json) {
                            Ok(v) => v,
                            Err(err) => {
                                if problem.is_none() {
                                    problem = Some(format!(
                                        "tool call `{name}` ({id}) arguments are not valid JSON: {err}"
                                    ));
                                }
                                Value::String(partial_json)
                            }
                        }
                    };
                    content.push(ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        provider_item_id,
                        extra: extras.remove(&index).unwrap_or_default(),
                    });
                }
                PartialBlock::Compaction(token) => content.push(ContentBlock::Compaction { token }),
                PartialBlock::Opaque { provider, item } => {
                    content.push(ContentBlock::Opaque { provider, item })
                }
            }
        }

        if !self.auxiliary.is_empty() {
            self.meta
                .warnings
                .push("Citations and built-in tool events retained in raw.stream_events".into());
        }
        let response = ChatResponse {
            message: Message::new(Role::Assistant, content),
            finish_reason: self.finish_reason,
            usage: self.usage,
            meta: self.meta,
            logprobs: self.logprobs,
            raw: (!self.auxiliary.is_empty())
                .then(|| serde_json::json!({"stream_events":self.auxiliary})),
        };
        (response, problem)
    }
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl StreamEvent {
    /// Bytes of generated content in this delta, for fallback usage estimates.
    pub fn generated_bytes(&self) -> u64 {
        match self {
            Self::TextDelta { text, .. } => text.len() as u64,
            Self::ReasoningDelta {
                text_delta,
                summary_delta,
                ..
            } => {
                text_delta.as_ref().map_or(0, String::len) as u64
                    + summary_delta.as_ref().map_or(0, String::len) as u64
            }
            Self::ToolUseInputDelta { partial_json, .. } => partial_json.len() as u64,
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_blocks_fold_in_order_between_other_blocks() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::TextDelta {
            block_index: 0,
            text: "Searching.".into(),
            logprob: None,
        });
        let call = serde_json::json!({"type": "server_tool_use", "id": "srvtoolu_1",
            "name": "web_search", "input": {"query": "rust"}});
        let result = serde_json::json!({"type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1", "content": []});
        acc.push(&StreamEvent::OpaqueBlock {
            block_index: 1,
            provider: "anthropic".into(),
            item: call.clone(),
        });
        acc.push(&StreamEvent::OpaqueBlock {
            block_index: 2,
            provider: "anthropic".into(),
            item: result.clone(),
        });
        acc.push(&StreamEvent::TextDelta {
            block_index: 3,
            text: "Found it.".into(),
            logprob: None,
        });
        let response = acc.try_finish().unwrap();
        assert_eq!(
            response.message.content,
            vec![
                ContentBlock::text("Searching."),
                ContentBlock::opaque("anthropic", call),
                ContentBlock::opaque("anthropic", result),
                ContentBlock::text("Found it."),
            ]
        );
        assert!(response.meta.warnings.is_empty());
    }

    #[test]
    fn opaque_event_and_block_round_trip_through_json() {
        let event = StreamEvent::OpaqueBlock {
            block_index: 4,
            provider: "openai".into(),
            item: serde_json::json!({"type": "mcp_approval_request", "id": "mcpr_1"}),
        };
        let json = serde_json::to_value(&event).unwrap();
        assert_eq!(json["event"], "opaque_block");
        assert_eq!(serde_json::from_value::<StreamEvent>(json).unwrap(), event);
        let block = ContentBlock::opaque("openai", serde_json::json!({"id": "mcpr_1"}));
        let json = serde_json::to_value(&block).unwrap();
        assert_eq!(json["type"], "opaque");
        assert_eq!(serde_json::from_value::<ContentBlock>(json).unwrap(), block);
    }
}
