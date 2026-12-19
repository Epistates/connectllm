//! AWS Bedrock InvokeModel for Claude models: the Anthropic Messages body, signed like Converse.
//!
//! Converse takes no system message in the middle of a conversation, no tool changes and no
//! `thinking.block_binding`. InvokeModel takes the Messages API body as it is, so every
//! request feature of [`AnthropicAdapter`] (in-place system messages, tool changes, preserved
//! thinking, citations) works the way it does there. The body differs in four ways: the model
//! id is in the URL, there is no `stream` field (the streaming operation is a different path),
//! `anthropic_version` is `bedrock-2023-05-31`, and the betas go in an `anthropic_beta` array
//! in the body instead of a header.

use crate::protocols::anthropic::{AnthropicAdapter, AnthropicStreamDecoder};
use crate::protocols::bedrock::{
    AwsEventStreamDecoder, AwsEventStreamFrame, BedrockConverseAdapter,
};
use crate::protocols::claude::ClaudeRules;
use crate::protocols::{classify_stream_error, json_body};
use crate::transport::{HttpTransport, extract_request_id, percent_encode_path_segment};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, ErrorProvenance,
    LlmError, ModelCapabilities, StreamEvent, WireProtocol,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

/// The `anthropic_version` Bedrock requires in the body.
const BEDROCK_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";
const PROTOCOL: &str = "bedrock_invoke";

/// Chat for Claude models on AWS Bedrock through `InvokeModel` and
/// `InvokeModelWithResponseStream`, as an alternative to [`BedrockConverseAdapter`].
///
/// Choose it for Claude models when a conversation needs what Converse cannot carry: system
/// messages in the middle of a conversation, tool changes
/// ([`ContentBlock::ToolAddition`](connectllm_core::ContentBlock::ToolAddition)), or
/// `thinking.block_binding` for preserved thinking. Keep Converse for other model families and
/// for everything a Messages body does not express. Everything else on the endpoint (embeddings,
/// rerank, token counting, discovery, batch and pass-through) stays on the Converse adapter it
/// wraps, which also supplies the host, the signer and the inference-profile handling.
///
/// Requests are `POST /model/{model}/invoke` and `/invoke-with-response-stream` on the runtime
/// host; the streaming response is AWS EventStream whose `chunk` frames carry base64 of the
/// Messages API's server-sent events. Thinking signatures and other opaque tokens carry the
/// `anthropic` protocol, as they are Anthropic's, so they replay on the Anthropic Messages API
/// too.
#[derive(Clone)]
pub struct BedrockInvokeAdapter {
    converse: Arc<BedrockConverseAdapter>,
    beta_headers: Vec<String>,
    capabilities: BTreeMap<String, ModelCapabilities>,
}

impl BedrockInvokeAdapter {
    /// Builds an adapter that sends chat through InvokeModel to the runtime host of
    /// `converse`, with the same signer and endpoint id.
    pub fn new(converse: Arc<BedrockConverseAdapter>) -> Self {
        Self {
            converse,
            beta_headers: Vec::new(),
            capabilities: BTreeMap::new(),
        }
    }

    /// The Converse adapter this one wraps: the rest of the Bedrock endpoint.
    pub fn converse(&self) -> &Arc<BedrockConverseAdapter> {
        &self.converse
    }

    /// Sets the `anthropic_beta` flags sent in the body of every chat request, replacing any
    /// set before. Flags the request needs (tool changes, block binding and the like) are
    /// added on top.
    pub fn with_beta_headers(mut self, betas: Vec<String>) -> Self {
        self.beta_headers = betas;
        self
    }

    /// Overrides the capabilities reported for `model`.
    pub fn with_model_capabilities(
        mut self,
        model: impl Into<String>,
        caps: ModelCapabilities,
    ) -> Self {
        self.capabilities.insert(model.into(), caps);
        self
    }

    /// The Messages encoder, pointed at the runtime host of the wrapped adapter.
    fn messages(&self) -> AnthropicAdapter {
        AnthropicAdapter::new(
            self.converse.endpoint_id(),
            self.converse.runtime_base_url(),
            self.converse.transport().clone(),
            self.converse.signer().clone(),
        )
        .with_beta_headers(self.beta_headers.clone())
    }

    /// The InvokeModel body for `req` and the warnings building it raised.
    pub(crate) fn build_invoke_body(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<(Value, Option<String>, Vec<String>), LlmError> {
        let messages = self.messages();
        let (mut body, emulated, warnings) = messages.build_request_body(ctx, req, false)?;
        let mut betas = Vec::new();
        messages.collect_betas(req, &mut betas);
        let Some(object) = body.as_object_mut() else {
            return Err(LlmError::invalid_request(
                "the Anthropic request body is not a JSON object",
            ));
        };
        object.remove("model");
        object.remove("stream");
        object.insert(
            "anthropic_version".into(),
            Value::String(BEDROCK_ANTHROPIC_VERSION.into()),
        );
        if !betas.is_empty() {
            object.insert("anthropic_beta".into(), json!(betas));
        }
        Ok((body, emulated, warnings))
    }

    fn url(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        operation: &str,
        warnings: &mut Vec<String>,
    ) -> Result<String, LlmError> {
        let model_id = self
            .converse
            .on_demand_model_id(ctx, &req.model, warnings)?;
        let path = format!(
            "/model/{}/{operation}",
            percent_encode_path_segment(&model_id)
        );
        HttpTransport::join_endpoint_url(self.converse.runtime_base_url(), &path)
    }
}

impl ChatModel for BedrockInvokeAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.capabilities.get(model).cloned().or_else(|| {
            let mut caps = self.converse.capabilities(model)?;
            let rules = ClaudeRules::for_model(model);
            caps.preserved_thinking |= rules.is_some_and(|r| r.preserved_thinking);
            caps.mid_conversation_system |= rules.is_some_and(|r| r.mid_conversation_system);
            Some(caps)
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (body, emulated, mut warnings) = self.build_invoke_body(ctx, &req)?;
            let body_bytes = json_body(&body, "Bedrock InvokeModel request")?;
            let url = self.url(ctx, &req, "invoke", &mut warnings)?;
            let (_, headers, resp_bytes) = self
                .converse
                .transport()
                .send_json(
                    ctx,
                    self.converse.signer().as_ref(),
                    self.converse.endpoint_id(),
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let mut resp = self
                .messages()
                .parse_response(
                    &resp_bytes,
                    req_id,
                    started.elapsed().as_millis() as u64,
                    emulated.as_deref(),
                    warnings,
                )
                .map_err(|err| {
                    super::chat_decode_failure(
                        err,
                        WireProtocol::BedrockInvoke,
                        &resp_bytes,
                        self.converse.endpoint_id(),
                        &req.model,
                    )
                })?;
            resp.meta.resolved_protocol = PROTOCOL.into();
            // Bedrock does not echo the model id; name the one that was asked for.
            if resp.meta.resolved_model.is_empty() || resp.meta.resolved_model == "unknown" {
                resp.meta.resolved_model = req.model.clone();
            }
            Ok(resp)
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let (body, emulated, mut warnings) = self.build_invoke_body(ctx, &req)?;
            let body_bytes = json_body(&body, "Bedrock InvokeModelWithResponseStream request")?;
            let url = self.url(ctx, &req, "invoke-with-response-stream", &mut warnings)?;
            let headers_in = vec![(
                "accept".to_string(),
                "application/vnd.amazon.eventstream".to_string(),
            )];
            let dispatch_started = std::time::Instant::now();
            let (_, headers, mut byte_stream) = self
                .converse
                .transport()
                .send_stream(
                    ctx,
                    self.converse.signer().as_ref(),
                    self.converse.endpoint_id(),
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &headers_in,
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let mut decoder = BedrockInvokeStreamDecoder::new(
                self.converse.endpoint_id().to_string(),
                req.model.clone(),
                req_id,
                warnings,
                emulated,
            );
            decoder.inner.meta.started = dispatch_started;
            let stream = async_stream::stream! {
                while let Some(chunk_res) = byte_stream.next().await {
                    match chunk_res {
                        Ok(bytes) => {
                            for item in decoder.push_bytes(&bytes) {
                                yield item;
                            }
                        }
                        Err(err) => {
                            yield Err(decoder.interrupted(err));
                            return;
                        }
                    }
                }
                for item in decoder.finish() {
                    yield item;
                }
            };
            Ok(Box::pin(stream) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

/// Decodes `InvokeModelWithResponseStream` output: EventStream frames whose `chunk` payloads
/// are `{"bytes": "<base64>"}` of one Messages API stream event each.
pub(crate) struct BedrockInvokeStreamDecoder {
    frames: AwsEventStreamDecoder,
    inner: AnthropicStreamDecoder,
    endpoint_id: String,
    model: String,
    provider_request_id: Option<String>,
    /// An exception or a malformed frame ended the stream; nothing follows it.
    failed: bool,
}

impl BedrockInvokeStreamDecoder {
    pub(crate) fn new(
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
        emulated_tool: Option<String>,
    ) -> Self {
        Self {
            frames: AwsEventStreamDecoder::new(),
            inner: AnthropicStreamDecoder::new(
                endpoint_id.clone(),
                model.clone(),
                provider_request_id.clone(),
                warnings,
            )
            .with_emulated_tool(emulated_tool),
            endpoint_id,
            model,
            provider_request_id,
            failed: false,
        }
    }

    fn provenance(&self) -> Box<ErrorProvenance> {
        Box::new(
            ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                .with_model(self.model.clone())
                .with_provider_request_id(self.provider_request_id.clone()),
        )
    }

    fn malformed(&self, what: &str, detail: impl std::fmt::Display) -> LlmError {
        LlmError::Transient {
            message: format!("invalid {what}: {detail}"),
            provenance: self.provenance(),
        }
    }

    fn exception(&self, frame: &AwsEventStreamFrame) -> LlmError {
        let kind = frame
            .headers
            .get(":exception-type")
            .or_else(|| frame.headers.get(":error-code"))
            .cloned()
            .unwrap_or_else(|| "BedrockStreamException".into());
        let payload: Value = serde_json::from_slice(&frame.payload).unwrap_or(Value::Null);
        let message = payload
            .get("message")
            .or_else(|| payload.get("Message"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| frame.headers.get(":error-message").cloned())
            .unwrap_or_else(|| {
                crate::transport::redact_secrets(&String::from_utf8_lossy(&frame.payload))
            });
        classify_stream_error(
            &json!({ "type": kind, "message": message }),
            &self.endpoint_id,
            &self.model,
            self.provider_request_id.as_deref(),
        )
    }

    /// The Messages API event a `chunk` frame carries, as the server-sent event it was.
    fn chunk_as_sse(&self, frame: &AwsEventStreamFrame) -> Result<Vec<u8>, LlmError> {
        let wrapper: Value = serde_json::from_slice(&frame.payload)
            .map_err(|err| self.malformed("Bedrock chunk payload", err))?;
        let encoded = wrapper
            .get("bytes")
            .and_then(Value::as_str)
            .ok_or_else(|| self.malformed("Bedrock chunk payload", "no `bytes`"))?;
        let event = STANDARD
            .decode(encoded)
            .map_err(|err| self.malformed("Bedrock chunk bytes", err))?;
        let kind = serde_json::from_slice::<Value>(&event)
            .map_err(|err| self.malformed("Bedrock chunk event", err))?
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message")
            .to_string();
        let mut sse = format!("event: {kind}\ndata: ").into_bytes();
        sse.extend_from_slice(&event);
        sse.extend_from_slice(b"\n\n");
        Ok(sse)
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        if self.failed {
            return out;
        }
        let (frames, frame_err) = self.frames.push_bytes(bytes);
        for frame in frames {
            let message_type = frame
                .headers
                .get(":message-type")
                .map(String::as_str)
                .unwrap_or("event");
            if message_type == "exception" || message_type == "error" {
                self.failed = true;
                out.push(Err(self.exception(&frame)));
                return out;
            }
            match self.chunk_as_sse(&frame) {
                Ok(sse) => out.extend(self.inner.push_bytes(&sse)),
                Err(err) => {
                    self.failed = true;
                    out.push(Err(err));
                    return out;
                }
            }
        }
        if let Some(message) = frame_err {
            self.failed = true;
            out.push(Err(self.malformed("AWS EventStream frame", message)));
        }
        Self::name_protocol(&mut out);
        out
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.inner.interrupted(err)
    }

    /// Ends the stream. One that stopped before `message_stop`, or inside a frame, is an error.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        if self.failed {
            return Vec::new();
        }
        let mut out = Vec::new();
        if !self.frames.is_empty() {
            self.failed = true;
            out.push(Err(self.inner.interrupted(self.malformed(
                "AWS EventStream frame",
                "the stream ended inside a frame",
            ))));
            return out;
        }
        out.extend(self.inner.finish());
        Self::name_protocol(&mut out);
        out
    }

    fn name_protocol(events: &mut [Result<StreamEvent, LlmError>]) {
        for event in events {
            if let Ok(StreamEvent::MessageEnd { meta, .. }) = event {
                meta.resolved_protocol = PROTOCOL.into();
            }
        }
    }
}
