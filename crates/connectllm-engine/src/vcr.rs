//! VCR record and replay of chat calls at the IR level, for tests that should not spend tokens.
//!
//! [`VcrInterceptor`] sits in the interceptor pipeline. In record mode it stores each
//! successful response, or each complete stream, as a JSON cassette named by a SHA-256 hash of
//! the request; in replay mode it answers from the cassette without calling the provider.
//! Because recording happens on IR types, a cassette replays the same way whichever provider
//! produced it.
//!
//! Cassettes hold the request's hash, not the request, but they do hold the full response
//! text, so treat a cassette directory like any other store of model output.

use crate::interceptor::{Interceptor, Next};
use crate::protocols::json_body;
use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatRequest, ChatResponse, LlmError, StreamEvent, Usage,
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static VCR_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
/// What a [`VcrInterceptor`] does with each call.
pub enum VcrMode {
    /// Calls the provider and records nothing; the interceptor is inert.
    Passthrough,
    /// Always calls the provider and records the result, overwriting any existing cassette.
    Record,
    /// Answers only from cassettes; a call without a cassette fails with
    /// `LlmError::InvalidRequest` and never reaches the provider.
    Replay,
    /// Replays when a cassette exists, otherwise calls the provider and records the result.
    RecordOrReplay,
}

#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
/// Delays inserted when replaying a recorded stream, to simulate a live provider's timing.
///
/// The default is no delay. Cancellation during a delay ends the stream with
/// `LlmError::Cancelled`.
pub struct StreamPacing {
    /// The delay before the first event (time to first token).
    pub ttft: Duration,
    /// The delay before each later event.
    pub per_event: Duration,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
/// The contents of one cassette file, tagged by `kind` (`chat` or `chat_stream`) in JSON.
pub enum VcrCassette {
    /// A recorded non-streaming call.
    Chat {
        /// The cassette key (see [`VcrInterceptor::cassette_key`]).
        request_hash: String,
        /// The response as the provider returned it.
        response: Box<ChatResponse>,
    },
    /// A recorded streaming call, from the first event through `StreamEvent::MessageEnd`.
    ChatStream {
        /// The cassette key (see [`VcrInterceptor::cassette_key`]).
        request_hash: String,
        /// The stream's events, in order.
        events: Vec<StreamEvent>,
    },
}

/// Deterministic IR-level record/replay interceptor for zero-token CI and TUI pacing tests.
///
/// Cassettes are files `{dir}/{key}.json`, written atomically (temporary file, then rename).
/// Only successful calls are recorded, and a stream only once its `MessageEnd` event arrives,
/// so an interrupted stream leaves no cassette. A failure to write a cassette is logged and
/// does not fail the call. Replayed responses, and the `MessageEnd` of replayed streams, have
/// `meta.replayed_from_vcr` set.
#[derive(Debug, Clone)]
pub struct VcrInterceptor {
    dir: PathBuf,
    mode: VcrMode,
    pacing: StreamPacing,
}

impl VcrInterceptor {
    /// An interceptor that keeps cassettes in `dir` (created on first write), with no replay
    /// pacing.
    pub fn new(dir: impl Into<PathBuf>, mode: VcrMode) -> Self {
        Self {
            dir: dir.into(),
            mode,
            pacing: StreamPacing::default(),
        }
    }

    /// Sets the delays used when replaying streams.
    pub fn with_stream_pacing(mut self, pacing: StreamPacing) -> Self {
        self.pacing = pacing;
        self
    }

    /// The cassette key for a call: the lowercase hex SHA-256 of `kind` (`chat` or
    /// `chat_stream`), the context's routing policy as JSON and the request as JSON, joined
    /// with `|`.
    ///
    /// Any change to the request or routing policy, including sampling parameters and
    /// metadata, gives a different key.
    ///
    /// # Errors
    ///
    /// `LlmError::InvalidRequest` when the request or routing policy cannot be serialized.
    pub fn cassette_key(
        kind: &str,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<String, LlmError> {
        let routing_json = json_body(&ctx.routing, "routing policy for VCR key")?;
        let req_json = json_body(req, "request for VCR key")?;

        let mut payload = Vec::with_capacity(kind.len() + routing_json.len() + req_json.len() + 2);
        payload.extend_from_slice(kind.as_bytes());
        payload.push(b'|');
        payload.extend_from_slice(&routing_json);
        payload.push(b'|');
        payload.extend_from_slice(&req_json);
        Ok(crate::crypto::sha256_hex(&payload))
    }

    fn cassette_path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    async fn write_cassette(&self, key: &str, cassette: &VcrCassette) -> Result<(), LlmError> {
        tokio::fs::create_dir_all(&self.dir).await.map_err(|err| {
            LlmError::transient(format!(
                "failed creating VCR dir `{}`: {err}",
                self.dir.display()
            ))
        })?;

        let final_path = self.cassette_path(key);
        let seq = VCR_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.dir.join(format!("{key}.{seq}.json.tmp"));
        let bytes = serde_json::to_vec_pretty(cassette).map_err(|err| {
            LlmError::invalid_request(format!("failed serializing VCR cassette: {err}"))
        })?;
        tokio::fs::write(&tmp_path, bytes).await.map_err(|err| {
            LlmError::transient(format!("failed writing VCR temp cassette: {err}"))
        })?;
        tokio::fs::rename(&tmp_path, &final_path)
            .await
            .map_err(|err| LlmError::transient(format!("failed finalizing VCR cassette: {err}")))?;
        Ok(())
    }

    async fn read_cassette(&self, key: &str) -> Result<Option<VcrCassette>, LlmError> {
        let path = self.cassette_path(key);
        match tokio::fs::read(&path).await {
            Ok(bytes) => {
                let cassette = serde_json::from_slice(&bytes).map_err(|err| {
                    LlmError::invalid_request(format!(
                        "corrupt VCR cassette `{}`: {err}",
                        path.display()
                    ))
                })?;
                Ok(Some(cassette))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(LlmError::transient(format!(
                "failed reading VCR cassette `{}`: {err}",
                path.display()
            ))),
        }
    }
}

/// Emits the replay receipt for a stream cassette at selection, whether or not the recording
/// reaches `MessageEnd`. A cassette without one (hand-written, or cut short by an error) takes
/// its route from `MessageStart` and its usage from the last `UsageUpdate`.
fn replay_stream_receipt(
    ctx: &CallContext,
    req: &ChatRequest,
    events: &[StreamEvent],
) -> Result<(), LlmError> {
    let (mut endpoint, mut model) = match &ctx.routing {
        connectllm_core::RoutingPolicy::Pinned { endpoint, model } => {
            (endpoint.as_str(), model.as_str())
        }
        _ => ("", req.model.as_str()),
    };
    let mut request_id = None;
    let mut usage = None;
    for event in events {
        match event {
            StreamEvent::MessageStart {
                endpoint: e,
                model: m,
                provider_request_id,
            } => {
                (endpoint, model) = (e, m);
                request_id = provider_request_id.as_deref().or(request_id);
            }
            StreamEvent::UsageUpdate { usage: u } => usage = Some(u),
            StreamEvent::MessageEnd { usage: u, meta, .. } => {
                (endpoint, model) = (&meta.resolved_endpoint, &meta.resolved_model);
                request_id = meta.provider_request_id.as_deref().or(request_id);
                usage = Some(u);
            }
            _ => {}
        }
    }
    let empty = Usage::default();
    crate::accounting::Attempt::replay(ctx, endpoint, model, request_id, usage.unwrap_or(&empty))
}

impl Interceptor for VcrInterceptor {
    fn as_builtin(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn intercept_chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            if self.mode == VcrMode::Passthrough {
                return next.run_chat(ctx, req).await;
            }

            let key = Self::cassette_key("chat", ctx, &req)?;
            if matches!(self.mode, VcrMode::Replay | VcrMode::RecordOrReplay) {
                if let Some(VcrCassette::Chat { mut response, .. }) =
                    self.read_cassette(&key).await?
                {
                    let meta = &response.meta;
                    crate::accounting::Attempt::replay(
                        ctx,
                        &meta.resolved_endpoint,
                        &meta.resolved_model,
                        meta.provider_request_id.as_deref(),
                        &response.usage,
                    )?;
                    response.meta.replayed_from_vcr = true;
                    return Ok(*response);
                }
                if self.mode == VcrMode::Replay {
                    return Err(LlmError::invalid_request(format!(
                        "missing VCR cassette `{key}` in Replay mode"
                    )));
                }
            }

            let response = next.run_chat(ctx, req).await?;
            // The upstream call succeeded and was paid for; a full disk or read-only cassette
            // directory must not turn it into an error.
            if let Err(err) = self
                .write_cassette(
                    &key,
                    &VcrCassette::Chat {
                        request_hash: key.clone(),
                        response: Box::new(response.clone()),
                    },
                )
                .await
            {
                tracing::warn!(cassette = key.as_str(), error = %err, "failed to record VCR cassette");
            }
            Ok(response)
        })
    }

    fn intercept_chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
        next: Next<'a>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            if self.mode == VcrMode::Passthrough {
                return next.run_chat_stream(ctx, req).await;
            }

            let key = Self::cassette_key("chat_stream", ctx, &req)?;
            if matches!(self.mode, VcrMode::Replay | VcrMode::RecordOrReplay) {
                if let Some(VcrCassette::ChatStream { events, .. }) =
                    self.read_cassette(&key).await?
                {
                    replay_stream_receipt(ctx, &req, &events)?;
                    let pacing = self.pacing;
                    let cancel = ctx.cancel.clone();
                    let replayed = async_stream::stream! {
                        for (idx, mut ev) in events.into_iter().enumerate() {
                            let delay = if idx == 0 { pacing.ttft } else { pacing.per_event };
                            if !delay.is_zero() {
                                tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => {
                                        yield Err(LlmError::Cancelled);
                                        return;
                                    }
                                    _ = tokio::time::sleep(delay) => {}
                                }
                            } else if cancel.is_cancelled() {
                                yield Err(LlmError::Cancelled);
                                return;
                            }
                            if let StreamEvent::MessageEnd { meta, .. } = &mut ev {
                                meta.replayed_from_vcr = true;
                            }
                            yield Ok(ev);
                        }
                    };
                    return Ok(
                        Box::pin(replayed) as BoxStream<'static, Result<StreamEvent, LlmError>>
                    );
                }
                if self.mode == VcrMode::Replay {
                    return Err(LlmError::invalid_request(format!(
                        "missing VCR stream cassette `{key}` in Replay mode"
                    )));
                }
            }

            let mut upstream = next.run_chat_stream(ctx, req).await?;
            let vcr = self.clone();
            // Only a complete stream is recorded, and it is written when `MessageEnd` arrives:
            // consumers stop polling after the terminal event, so waiting for the end of the
            // stream would never record anything.
            let recorded = async_stream::stream! {
                let mut collected = Vec::new();
                while let Some(item) = upstream.next().await {
                    match item {
                        Ok(ev) => {
                            let terminal = matches!(ev, StreamEvent::MessageEnd { .. });
                            collected.push(ev.clone());
                            if terminal {
                                if let Err(err) = vcr.write_cassette(
                                    &key,
                                    &VcrCassette::ChatStream {
                                        request_hash: key.clone(),
                                        events: std::mem::take(&mut collected),
                                    },
                                ).await {
                                    tracing::warn!(cassette = key.as_str(), error = %err, "failed to record VCR stream cassette");
                                }
                                yield Ok(ev);
                                return;
                            }
                            yield Ok(ev);
                        }
                        Err(err) => {
                            yield Err(err);
                            return;
                        }
                    }
                }
            };

            Ok(Box::pin(recorded) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}
