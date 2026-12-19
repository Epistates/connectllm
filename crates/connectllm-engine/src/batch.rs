//! Batch inference: the provider batch APIs and a disk-backed batch spool for local models.
//!
//! The adapters that support batches implement `connectllm_core::BatchModel`:
//!
//! - Anthropic: the Message Batches API (`/v1/messages/batches`).
//! - OpenAI and Azure OpenAI: the Files and Batch APIs (`/files`, `/batches`); input is uploaded
//!   as JSONL (`/v1/responses` lines for a Responses endpoint, Chat Completions lines otherwise)
//!   and results are read from the output and error files.
//! - Gemini: `:batchGenerateContent`.
//! - Vertex AI and Bedrock: `batchPredictionJobs` and model invocation jobs, staged through the
//!   GCS and S3 blob stagers in `cloud_auth`.
//!
//! [`LocalBatchSpool`] runs a batch against any `ChatModel` in this process, persisting its
//! progress to disk, so local runtimes get the same batch interface.
//!
//! Every submit is checked first against the endpoint's `BatchCapabilities`: the idempotency key
//! must not be empty, the input kind must be supported, item counts must fall within the
//! endpoint's limits, and a routing policy that requires zero data retention rejects endpoints
//! whose batches are not ZDR-compatible.

use crate::client::load_jsonl_items;
use crate::crypto::sha256_hex;
#[cfg(feature = "anthropic")]
use crate::protocols::AnthropicAdapter;
#[cfg(any(feature = "anthropic", feature = "openai"))]
use crate::protocols::JsonlParser;
#[cfg(feature = "openai")]
use crate::protocols::{OpenAiChatAdapter, OpenResponsesAdapter};
#[cfg(any(feature = "anthropic", feature = "openai"))]
use crate::transport::HttpTransport;
#[cfg(feature = "openai")]
use connectllm_core::{AuthSigner, ChatRequest, ChatResponse};
use connectllm_core::{
    BatchCapabilities, BatchInput, BatchItem, BatchJob, BatchModel, BatchRowOutcome, BatchState,
    BatchSubmitRequest, BoxFuture, BoxStream, CallContext, CancellationToken, ChatModel,
    ErrorDisposition, ErrorProvenance, LlmError, RoutingPolicy,
};
#[cfg(any(feature = "anthropic", feature = "openai"))]
use futures_util::StreamExt;
#[cfg(any(feature = "anthropic", feature = "openai"))]
use http::Method;
#[cfg(any(feature = "anthropic", feature = "openai"))]
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::AsyncBufReadExt;
use tokio::sync::{Mutex, Semaphore};

static MANIFEST_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
#[cfg(feature = "anthropic")]
const ANTHROPIC_VERSION: &str = "2023-06-01";

pub(crate) fn preflight_batch_submit(
    ctx: &CallContext,
    caps: &BatchCapabilities,
    endpoint_id: &str,
    req: &BatchSubmitRequest,
) -> Result<(), LlmError> {
    if req.idempotency_key.trim().is_empty() {
        return Err(LlmError::invalid_request(
            "batch idempotency_key must not be empty",
        ));
    }
    if !caps.supported {
        return Err(LlmError::unsupported(
            "batch inference",
            endpoint_id.to_string(),
            req.model.clone(),
        ));
    }

    if matches!(
        ctx.routing,
        RoutingPolicy::Smart {
            require_zdr: true,
            ..
        }
    ) && !caps.zdr_compatible
    {
        return Err(LlmError::unsupported(
            "zdr_compatible batch",
            endpoint_id.to_string(),
            req.model.clone(),
        ));
    }

    match &req.input {
        BatchInput::Inline { items } => {
            if !caps.supports_inline {
                return Err(LlmError::unsupported(
                    "inline batch input",
                    endpoint_id.to_string(),
                    req.model.clone(),
                ));
            }
            let mut rules = BatchRowRules::new(caps, endpoint_id, &req.model);
            for row in items {
                rules.check(row)?;
            }
            rules.finish()?;
        }
        BatchInput::JsonlPath { .. } => {
            if !caps.supports_file_upload {
                return Err(LlmError::unsupported(
                    "file upload batch input",
                    endpoint_id.to_string(),
                    req.model.clone(),
                ));
            }
        }
        BatchInput::ExternalUri { .. } => {
            if !caps.supports_external_uri {
                return Err(LlmError::unsupported(
                    "external URI batch input",
                    endpoint_id.to_string(),
                    req.model.clone(),
                ));
            }
        }
        _ => {
            return Err(LlmError::unsupported(
                "batch input kind",
                endpoint_id.to_string(),
                req.model.clone(),
            ));
        }
    }

    Ok(())
}

/// Validate portable rows while encoding. Only the encoded upload, IDs and
/// current row remain live, rather than a second copy of the entire request IR.
#[cfg(any(feature = "openai", feature = "anthropic"))]
async fn encode_file_rows(
    path: &Path,
    caps: &BatchCapabilities,
    endpoint: &str,
    model: &str,
    mut encode: impl FnMut(&BatchItem) -> Result<(), LlmError>,
) -> Result<(), LlmError> {
    let mut rows = crate::client::JsonlItemReader::open(path).await?;
    let mut rules = BatchRowRules::new(caps, endpoint, model);
    while let Some(mut item) = rows.next_item().await? {
        if item.request.model.is_empty() {
            model.clone_into(&mut item.request.model);
        }
        rules.check(&item)?;
        encode(&item)?;
    }
    rules.finish()
}

/// The rules every row of a batch submission must follow, applied one row at a time so a JSONL
/// file can be checked as it streams: each custom ID nonempty and unique, each row's model empty
/// or the submission's, the rows within the endpoint's byte limit (counted as portable
/// `BatchItem` JSON lines) and, once every row is in, the row count within its item limits.
pub(crate) struct BatchRowRules<'a> {
    caps: &'a BatchCapabilities,
    endpoint_id: &'a str,
    model: &'a str,
    ids: HashSet<String>,
    size: u64,
    count: u64,
}

impl<'a> BatchRowRules<'a> {
    pub(crate) fn new(caps: &'a BatchCapabilities, endpoint_id: &'a str, model: &'a str) -> Self {
        Self {
            caps,
            endpoint_id,
            model,
            ids: HashSet::new(),
            size: 0,
            count: 0,
        }
    }

    pub(crate) fn check(&mut self, row: &BatchItem) -> Result<(), LlmError> {
        if row.custom_id.trim().is_empty() || !self.ids.insert(row.custom_id.clone()) {
            return Err(LlmError::invalid_request(
                "batch needs unique nonempty custom IDs",
            ));
        }
        if !row.request.model.is_empty() && row.request.model != self.model {
            return Err(LlmError::invalid_request(
                "batch row model differs from submission model",
            ));
        }
        if let Some(limit) = self.caps.max_bytes {
            self.size = self.size.saturating_add(
                serde_json::to_vec(row)
                    .map_err(|e| LlmError::invalid_request(e.to_string()))?
                    .len() as u64
                    + 1,
            );
            if self.size > limit {
                return Err(LlmError::invalid_request("batch exceeds byte limit"));
            }
        }
        self.count += 1;
        Ok(())
    }

    /// The submission's model.
    #[cfg(any(feature = "vertex", feature = "bedrock"))]
    pub(crate) fn model(&self) -> &'a str {
        self.model
    }

    pub(crate) fn finish(self) -> Result<(), LlmError> {
        let (count, endpoint_id) = (self.count, self.endpoint_id);
        if let Some(min) = self.caps.min_items
            && count < min
        {
            return Err(LlmError::invalid_request(format!(
                "endpoint `{endpoint_id}` requires at least {min} batch items (got {count})"
            )));
        }
        if let Some(max) = self.caps.max_items
            && count > max
        {
            return Err(LlmError::invalid_request(format!(
                "endpoint `{endpoint_id}` allows at most {max} batch items (got {count})"
            )));
        }
        Ok(())
    }
}

/// How to treat one failed row of a provider batch, from what the provider reports about it: an
/// HTTP status or `google.rpc.Code` (`code`), and an error or status name (`name`, such as
/// `RESOURCE_EXHAUSTED`, `ThrottlingException` or `batch_expired`).
///
/// A row that failed for a transient reason (throttling, an overloaded or failing server, an
/// expired completion window) is `RetryAfter`; a cancelled row is `Cancelled`; anything else,
/// including an unrecognized failure, is `DeadLetterRow`. A single row never halts the pipeline.
#[cfg(any(
    feature = "openai",
    feature = "gemini",
    feature = "vertex",
    feature = "bedrock"
))]
pub(crate) fn batch_row_disposition(code: Option<i64>, name: Option<&str>) -> ErrorDisposition {
    if let Some(name) = name.map(str::trim).filter(|n| !n.is_empty()) {
        let upper = name.to_ascii_uppercase().replace(['-', ' '], "_");
        match upper.as_str() {
            "CANCELLED" | "CANCELED" | "BATCH_CANCELLED" | "BATCH_CANCELED" => {
                return ErrorDisposition::Cancelled;
            }
            "RESOURCE_EXHAUSTED"
            | "UNAVAILABLE"
            | "DEADLINE_EXCEEDED"
            | "INTERNAL"
            | "ABORTED"
            | "DATA_LOSS"
            | "BATCH_EXPIRED"
            | "EXPIRED"
            | "RATE_LIMIT_EXCEEDED"
            | "RATE_LIMIT_ERROR"
            | "SERVER_ERROR"
            | "OVERLOADED_ERROR"
            | "API_ERROR"
            | "TOO_MANY_REQUESTS"
            | "THROTTLINGEXCEPTION"
            | "SERVICEUNAVAILABLEEXCEPTION"
            | "INTERNALSERVEREXCEPTION"
            | "MODELTIMEOUTEXCEPTION"
            | "MODELNOTREADYEXCEPTION"
            | "MODELERROREXCEPTION"
            | "SERVICEQUOTAEXCEEDEDEXCEPTION" => return ErrorDisposition::RetryAfter(None),
            _ => {}
        }
    }
    match code {
        // HTTP statuses.
        Some(408 | 425 | 429) => ErrorDisposition::RetryAfter(None),
        Some(c) if (500..600).contains(&c) => ErrorDisposition::RetryAfter(None),
        // google.rpc.Code: CANCELLED.
        Some(1) => ErrorDisposition::Cancelled,
        // UNKNOWN, DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED, ABORTED, INTERNAL, UNAVAILABLE,
        // DATA_LOSS.
        Some(2 | 4 | 8 | 10 | 13 | 14 | 15) => ErrorDisposition::RetryAfter(None),
        _ => ErrorDisposition::DeadLetterRow,
    }
}

/// [`batch_row_disposition`] for a row whose only error report is free text, such as a Vertex AI
/// batch row's `status` string (`Bad Request: {"error": {"code": 400, …, "status":
/// "INVALID_ARGUMENT"}}`): the JSON error object embedded in the text when there is one, else a
/// `google.rpc` status name or HTTP reason phrase found in it.
#[cfg(feature = "vertex")]
pub(crate) fn batch_row_disposition_from_text(text: &str) -> ErrorDisposition {
    if let (Some(start), Some(end)) = (text.find('{'), text.rfind('}'))
        && start < end
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text[start..=end])
    {
        let err = val.get("error").unwrap_or(&val);
        let code = err.get("code").and_then(serde_json::Value::as_i64);
        let name = err.get("status").and_then(serde_json::Value::as_str);
        if code.is_some() || name.is_some() {
            return batch_row_disposition(code, name);
        }
    }
    let upper = text.to_ascii_uppercase();
    for (needle, disposition) in [
        ("RESOURCE_EXHAUSTED", ErrorDisposition::RetryAfter(None)),
        ("UNAVAILABLE", ErrorDisposition::RetryAfter(None)),
        ("DEADLINE_EXCEEDED", ErrorDisposition::RetryAfter(None)),
        ("TOO MANY REQUESTS", ErrorDisposition::RetryAfter(None)),
        ("INTERNAL SERVER ERROR", ErrorDisposition::RetryAfter(None)),
        ("SERVICE UNAVAILABLE", ErrorDisposition::RetryAfter(None)),
        ("GATEWAY TIMEOUT", ErrorDisposition::RetryAfter(None)),
        ("CANCELLED", ErrorDisposition::Cancelled),
    ] {
        if upper.contains(needle) {
            return disposition;
        }
    }
    ErrorDisposition::DeadLetterRow
}

// ---------------------------------------------------------------------------
// Anthropic Message Batches (/v1/messages/batches)
// ---------------------------------------------------------------------------

/// The Message Batches request body, `{"requests":[{"custom_id","params"},…]}`, serialized
/// one request at a time straight into bytes, so the encoded batch is never also held as a JSON
/// tree.
/// `items` without server-side refusal fallbacks, which the Message Batches API doesn't run.
/// Strict policy fails instead.
#[cfg(feature = "anthropic")]
pub(crate) fn without_refusal_fallbacks<'a>(
    ctx: &CallContext,
    endpoint: &str,
    items: &'a [BatchItem],
) -> Result<std::borrow::Cow<'a, [BatchItem]>, LlmError> {
    if items
        .iter()
        .all(|item| item.request.refusal_fallbacks.is_none())
    {
        return Ok(std::borrow::Cow::Borrowed(items));
    }
    let mut out = items.to_vec();
    let mut warnings = Vec::new();
    for item in &mut out {
        if item.request.refusal_fallbacks.take().is_some() {
            crate::protocols::claude::degrade(
                ctx,
                endpoint,
                &item.request.model,
                "server-side refusal fallbacks in a batch",
                "Anthropic Message Batches don't run refusal fallbacks; dropped",
                &mut warnings,
            )?;
        }
    }
    for warning in warnings {
        tracing::warn!(endpoint, "{warning}");
    }
    Ok(std::borrow::Cow::Owned(out))
}

#[cfg(feature = "anthropic")]
pub(crate) fn build_anthropic_batch_submit_body(
    adapter: &AnthropicAdapter,
    ctx: &CallContext,
    items: &[BatchItem],
) -> Result<Vec<u8>, LlmError> {
    let mut out = Vec::from(&b"{\"requests\":["[..]);
    for item in items {
        append_anthropic_row(adapter, ctx, item, &mut out)?;
    }
    out.extend_from_slice(b"]}");
    Ok(out)
}

#[cfg(feature = "anthropic")]
fn append_anthropic_row(
    adapter: &AnthropicAdapter,
    ctx: &CallContext,
    item: &BatchItem,
    out: &mut Vec<u8>,
) -> Result<(), LlmError> {
    let (params, _, _) = adapter.build_request_body(ctx, &item.request, false)?;
    if out.last() != Some(&b'[') {
        out.push(b',');
    }
    serde_json::to_writer(
        &mut *out,
        &json!({
            "custom_id": item.custom_id,
            "params": params,
        }),
    )
    .map_err(|err| {
        LlmError::invalid_request(format!("failed encoding Anthropic batch request: {err}"))
    })?;
    Ok(())
}

#[cfg(feature = "anthropic")]
pub(crate) fn parse_anthropic_batch_job(
    endpoint_id: &str,
    bytes: &[u8],
) -> Result<BatchJob, LlmError> {
    let val: Value = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::invalid_request(format!("invalid Anthropic batch job JSON: {err}"))
    })?;
    let id = val
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let counts = val.get("request_counts").unwrap_or(&Value::Null);
    let processing = counts
        .get("processing")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let succeeded = counts.get("succeeded").and_then(Value::as_u64).unwrap_or(0);
    let errored = counts.get("errored").and_then(Value::as_u64).unwrap_or(0);
    let canceled = counts.get("canceled").and_then(Value::as_u64).unwrap_or(0);
    let expired = counts.get("expired").and_then(Value::as_u64).unwrap_or(0);
    let total = processing + succeeded + errored + canceled + expired;
    let failed = errored + canceled + expired;

    let state = match val.get("processing_status").and_then(Value::as_str) {
        Some("in_progress") => BatchState::InProgress,
        Some("canceling") => BatchState::Cancelling,
        Some("ended") => {
            if canceled > 0 && succeeded == 0 && errored == 0 {
                BatchState::Cancelled
            } else if expired > 0 && succeeded == 0 {
                BatchState::Expired
            } else {
                BatchState::Completed
            }
        }
        _ => BatchState::InProgress,
    };

    let output_uri = val
        .get("results_url")
        .and_then(Value::as_str)
        .map(str::to_string);

    Ok({
        let mut job = BatchJob::new(id, endpoint_id.to_string(), state);
        job.total = total;
        job.completed = succeeded;
        job.failed = failed;
        job.output_uri = output_uri;
        job
    })
}

#[cfg(feature = "anthropic")]
pub(crate) fn parse_anthropic_batch_result_line(
    adapter: &AnthropicAdapter,
    line: &str,
) -> BatchRowOutcome {
    let Ok(mut val) = serde_json::from_str::<Value>(line) else {
        return BatchRowOutcome::failure(
            String::new(),
            format!("invalid Anthropic batch result JSONL: {line}"),
            ErrorDisposition::HaltPipeline,
        );
    };
    let custom_id = val
        .get("custom_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut res = val.get_mut("result").map(Value::take).unwrap_or_default();
    if res.get("type").and_then(Value::as_str) == Some("succeeded") {
        // The message moves out of the parsed line rather than being serialized and parsed
        // again.
        let message = res.get_mut("message").map(Value::take).unwrap_or_default();
        return match adapter.parse_response_value(message, None, 0, None, Vec::new()) {
            Ok(chat_resp) => BatchRowOutcome::success(custom_id, chat_resp),
            Err(err) => BatchRowOutcome::failure(custom_id, err.to_string(), err.disposition()),
        };
    }
    match res.get("type").and_then(Value::as_str) {
        Some("errored") => {
            let err_obj = res.get("error").unwrap_or(&res);
            let msg = err_obj
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Anthropic batch row errored")
                .to_string();
            let etype = err_obj.get("type").and_then(Value::as_str).unwrap_or("");
            let disp = if etype == "invalid_request_error" {
                ErrorDisposition::DeadLetterRow
            } else {
                ErrorDisposition::RetryAfter(None)
            };
            BatchRowOutcome::failure(custom_id, msg, disp)
        }
        Some("canceled") => BatchRowOutcome::failure(
            custom_id,
            "batch item canceled",
            ErrorDisposition::Cancelled,
        ),
        Some("expired") => BatchRowOutcome::failure(
            custom_id,
            "batch item expired",
            ErrorDisposition::RetryAfter(None),
        ),
        _ => BatchRowOutcome::failure(
            custom_id,
            "unknown Anthropic batch result type",
            ErrorDisposition::HaltPipeline,
        ),
    }
}

#[cfg(feature = "anthropic")]
impl BatchModel for AnthropicAdapter {
    fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
        let mut caps = BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = true;
        caps.supports_file_upload = true;
        caps.min_items = Some(1);
        caps.max_items = Some(100_000);
        caps.max_bytes = Some(256 * 1024 * 1024);
        caps.cache_stacking = true;
        caps
    }

    fn submit_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let caps = self.batch_capabilities(&req.model);
            preflight_batch_submit(ctx, &caps, &self.endpoint_id, &req)?;
            let mut betas = Vec::new();
            let body_bytes = match &req.input {
                BatchInput::Inline { items } => {
                    let items = without_refusal_fallbacks(ctx, &self.endpoint_id, items)?;
                    for item in items.iter() {
                        self.collect_betas(&item.request, &mut betas);
                    }
                    build_anthropic_batch_submit_body(self, ctx, &items)?
                }
                BatchInput::JsonlPath { path } => {
                    let mut body = Vec::from(&br#"{"requests":["#[..]);
                    encode_file_rows(path, &caps, &self.endpoint_id, &req.model, |item| {
                        let row = without_refusal_fallbacks(
                            ctx,
                            &self.endpoint_id,
                            std::slice::from_ref(item),
                        )?;
                        self.collect_betas(&row[0].request, &mut betas);
                        append_anthropic_row(self, ctx, &row[0], &mut body)?;
                        if caps.max_bytes.is_some_and(|n| body.len() as u64 > n) {
                            return Err(LlmError::invalid_request(
                                "encoded Anthropic batch exceeds byte limit",
                            ));
                        }
                        Ok(())
                    })
                    .await?;
                    body.extend_from_slice(b"]}");
                    body
                }
                _ => unreachable!("caught by preflight"),
            };
            if caps.max_bytes.is_some_and(|n| body_bytes.len() as u64 > n) {
                return Err(LlmError::invalid_request(
                    "encoded Anthropic batch exceeds byte limit",
                ));
            }
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/v1/messages/batches")?;
            let mut headers = vec![
                ("anthropic-version".into(), ANTHROPIC_VERSION.into()),
                ("x-idempotency-key".into(), req.idempotency_key.clone()),
            ];
            if !betas.is_empty() {
                headers.push(("anthropic-beta".into(), betas.join(",")));
            }
            let (_, _, resp) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &headers,
                    Some(body_bytes),
                )
                .await?;
            parse_anthropic_batch_job(&self.endpoint_id, &resp)
        })
    }

    fn batch_status<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(
                &self.base_url,
                &format!("/v1/messages/batches/{job_id}"),
            )?;
            let headers = vec![("anthropic-version".into(), ANTHROPIC_VERSION.into())];
            let (_, _, resp) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::GET,
                    &headers,
                    None,
                )
                .await?;
            parse_anthropic_batch_job(&self.endpoint_id, &resp)
        })
    }

    fn cancel_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(
                &self.base_url,
                &format!("/v1/messages/batches/{job_id}/cancel"),
            )?;
            let headers = vec![("anthropic-version".into(), ANTHROPIC_VERSION.into())];
            let (_, _, resp) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::POST,
                    &headers,
                    None,
                )
                .await?;
            parse_anthropic_batch_job(&self.endpoint_id, &resp)
        })
    }

    fn stream_batch_results<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>
    {
        Box::pin(async move {
            let job = self.batch_status(ctx, job_id).await?;
            let results_url = job.output_uri.ok_or_else(|| {
                LlmError::invalid_request(format!(
                    "Anthropic batch `{job_id}` has no results_url yet"
                ))
            })?;
            let headers = vec![("anthropic-version".into(), ANTHROPIC_VERSION.into())];
            let (_, _, mut bytes_stream) = self
                .transport
                .send_stream(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &results_url,
                    Method::GET,
                    &headers,
                    None,
                )
                .await?;
            let adapter = self.clone();
            let mut parser = JsonlParser::new();
            let stream = async_stream::try_stream! {
                let mut seen=HashSet::new();
                loop{
                    let next=bytes_stream.next().await.transpose()?;
                    let lines=if let Some(chunk)=&next{parser.push_bytes(chunk)?}else{parser.finish()?.into_iter().collect()};
                    for line in lines{
                        let row=parse_anthropic_batch_result_line(&adapter,&line);
                        if row.custom_id.is_empty()||!seen.insert(row.custom_id.clone()){Err(LlmError::transient("missing or duplicate batch result ID"))?;}
                        yield row;
                    }
                    if next.is_none(){break;}
                }
                if job.total>0&&seen.len() as u64!=job.total{Err(LlmError::transient("batch result count does not match submitted count"))?;}
            };
            Ok(Box::pin(stream) as BoxStream<'static, Result<BatchRowOutcome, LlmError>>)
        })
    }
}

// ---------------------------------------------------------------------------
// OpenAI Batch API (/v1/files + /v1/batches)
// ---------------------------------------------------------------------------

/// One of the OpenAI wire protocols an OpenAI Batch API job can run: what each JSONL line
/// encodes and posts to, and how a row's response body decodes.
#[cfg(feature = "openai")]
pub(crate) trait OpenAiBatchCodec: Clone + Send + Sync + 'static {
    fn batch_endpoint_id(&self) -> &str;
    fn batch_transport(&self) -> &HttpTransport;
    fn batch_signer(&self) -> &dyn AuthSigner;
    /// The URL of a Files or Batch API resource (`/files`, `/batches/{id}`).
    fn batch_resource_url(&self, relative_path: &str) -> Result<String, LlmError>;
    /// The `url` of every JSONL line, which is also the batch's `endpoint`.
    fn batch_line_url(&self) -> &'static str;
    fn encode_batch_body(&self, ctx: &CallContext, req: &ChatRequest) -> Result<Value, LlmError>;
    fn parse_batch_body(
        &self,
        body: Value,
        provider_request_id: Option<String>,
    ) -> Result<ChatResponse, LlmError>;
}

/// Chat Completions lines (`/v1/chat/completions`, or `/chat/completions` on Azure OpenAI).
#[cfg(feature = "openai")]
impl OpenAiBatchCodec for OpenAiChatAdapter {
    fn batch_endpoint_id(&self) -> &str {
        &self.endpoint_id
    }
    fn batch_transport(&self) -> &HttpTransport {
        &self.transport
    }
    fn batch_signer(&self) -> &dyn AuthSigner {
        self.signer.as_ref()
    }
    fn batch_resource_url(&self, relative_path: &str) -> Result<String, LlmError> {
        self.resource_endpoint_url(relative_path)
    }
    fn batch_line_url(&self) -> &'static str {
        if self.is_azure() {
            "/chat/completions"
        } else {
            "/v1/chat/completions"
        }
    }
    fn encode_batch_body(&self, ctx: &CallContext, req: &ChatRequest) -> Result<Value, LlmError> {
        Ok(self.build_request_body(ctx, req, false)?.0)
    }
    fn parse_batch_body(
        &self,
        body: Value,
        provider_request_id: Option<String>,
    ) -> Result<ChatResponse, LlmError> {
        self.parse_response_value(body, provider_request_id, 0, Vec::new())
    }
}

/// Responses API lines (`/v1/responses`), encoded and decoded with the Responses codec.
#[cfg(feature = "openai")]
impl OpenAiBatchCodec for OpenResponsesAdapter {
    fn batch_endpoint_id(&self) -> &str {
        &self.endpoint_id
    }
    fn batch_transport(&self) -> &HttpTransport {
        &self.transport
    }
    fn batch_signer(&self) -> &dyn AuthSigner {
        self.signer.as_ref()
    }
    fn batch_resource_url(&self, relative_path: &str) -> Result<String, LlmError> {
        HttpTransport::join_endpoint_url(&self.base_url, relative_path)
    }
    fn batch_line_url(&self) -> &'static str {
        "/v1/responses"
    }
    fn encode_batch_body(&self, ctx: &CallContext, req: &ChatRequest) -> Result<Value, LlmError> {
        Ok(self.build_request_body(ctx, req, false)?.0)
    }
    fn parse_batch_body(
        &self,
        body: Value,
        provider_request_id: Option<String>,
    ) -> Result<ChatResponse, LlmError> {
        self.parse_response_value(body, provider_request_id, 0, Vec::new())
    }
}

/// Appends one JSONL line per item to `out` and returns the number of bytes appended.
#[cfg(feature = "openai")]
pub(crate) fn encode_openai_batch_jsonl_into<C: OpenAiBatchCodec>(
    codec: &C,
    ctx: &CallContext,
    items: &[BatchItem],
    out: &mut Vec<u8>,
) -> Result<u64, LlmError> {
    let start = out.len();
    let url = codec.batch_line_url();
    for item in items {
        let line = json!({
            "custom_id": item.custom_id,
            "method": "POST",
            "url": url,
            "body": codec.encode_batch_body(ctx, &item.request)?,
        });
        serde_json::to_writer(&mut *out, &line).map_err(|err| {
            LlmError::invalid_request(format!("failed encoding OpenAI batch line: {err}"))
        })?;
        out.push(b'\n');
    }
    Ok((out.len() - start) as u64)
}

#[cfg(all(test, feature = "openai"))]
pub(crate) fn encode_openai_batch_jsonl<C: OpenAiBatchCodec>(
    codec: &C,
    ctx: &CallContext,
    items: &[BatchItem],
) -> Result<Vec<u8>, LlmError> {
    let mut out = Vec::new();
    encode_openai_batch_jsonl_into(codec, ctx, items, &mut out)?;
    Ok(out)
}

/// A `multipart/form-data` Files API upload with `purpose=batch` and one file part, whose
/// content `write_file` appends in place, so the JSONL is never held twice.
#[cfg(feature = "openai")]
#[cfg(all(test, feature = "anthropic", feature = "bedrock", feature = "vertex"))]
pub(crate) fn build_multipart_batch_upload<E>(
    boundary: &str,
    filename: &str,
    capacity_hint: usize,
    write_file: impl FnOnce(&mut Vec<u8>) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    let mut buf = multipart_header(boundary, filename, capacity_hint);
    write_file(&mut buf)?;
    finish_multipart(&mut buf, boundary);
    Ok(buf)
}

#[cfg(feature = "openai")]
fn multipart_header(boundary: &str, filename: &str, capacity_hint: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(capacity_hint + 256);
    buf.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n"
        )
        .as_bytes(),
    );
    buf.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/jsonl\r\n\r\n"
        )
        .as_bytes(),
    );
    buf
}
#[cfg(feature = "openai")]
fn finish_multipart(buf: &mut Vec<u8>, boundary: &str) {
    buf.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
}

#[cfg(feature = "openai")]
pub(crate) fn parse_openai_batch_job(
    endpoint_id: &str,
    bytes: &[u8],
) -> Result<BatchJob, LlmError> {
    let val: Value = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::invalid_request(format!("invalid OpenAI batch job JSON: {err}"))
    })?;
    let id = val
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let state = match val.get("status").and_then(Value::as_str) {
        Some("validating") => BatchState::Validating,
        Some("in_progress") => BatchState::InProgress,
        Some("finalizing") => BatchState::Finalizing,
        Some("completed") => BatchState::Completed,
        Some("failed") => BatchState::Failed,
        Some("cancelling") => BatchState::Cancelling,
        Some("cancelled") => BatchState::Cancelled,
        Some("expired") => BatchState::Expired,
        _ => BatchState::InProgress,
    };
    let counts = val.get("request_counts").unwrap_or(&Value::Null);
    let total = counts.get("total").and_then(Value::as_u64).unwrap_or(0);
    let completed = counts.get("completed").and_then(Value::as_u64).unwrap_or(0);
    let failed = counts.get("failed").and_then(Value::as_u64).unwrap_or(0);
    let output_uri = val
        .get("output_file_id")
        .and_then(Value::as_str)
        .map(str::to_string);

    Ok({
        let mut job = BatchJob::new(id, endpoint_id.to_string(), state);
        job.total = total;
        job.completed = completed;
        job.failed = failed;
        job.output_uri = output_uri;
        job.error_uri = val
            .get("error_file_id")
            .and_then(Value::as_str)
            .map(String::from);
        job
    })
}

/// One line of an OpenAI batch output or error file.
///
/// A row the batch never ran (`batch_expired`) or a `429`/`5xx` response is `RetryAfter`; a
/// cancelled row is `Cancelled`; any other error, including a `4xx` response, is
/// `DeadLetterRow`.
#[cfg(feature = "openai")]
pub(crate) fn parse_openai_batch_result_line<C: OpenAiBatchCodec>(
    codec: &C,
    line: &str,
) -> BatchRowOutcome {
    let Ok(mut val) = serde_json::from_str::<Value>(line) else {
        return BatchRowOutcome::failure(
            String::new(),
            format!("invalid OpenAI batch output JSONL: {line}"),
            ErrorDisposition::HaltPipeline,
        );
    };
    let custom_id = val
        .get("custom_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("OpenAI batch item error")
            .to_string();
        let disposition = batch_row_disposition(None, err.get("code").and_then(Value::as_str));
        return BatchRowOutcome::failure(custom_id, msg, disposition);
    }

    let resp_obj = val.get("response").unwrap_or(&Value::Null);
    let status_code = resp_obj
        .get("status_code")
        .and_then(Value::as_u64)
        .unwrap_or(200);
    let body_val = resp_obj.get("body").unwrap_or(&Value::Null);
    if !(200..300).contains(&status_code) {
        let err = body_val.get("error").unwrap_or(&Value::Null);
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("OpenAI batch row HTTP error")
            .to_string();
        let disposition = batch_row_disposition(
            i64::try_from(status_code).ok(),
            err.get("type")
                .or_else(|| err.get("code"))
                .and_then(Value::as_str),
        );
        return BatchRowOutcome::failure(custom_id, msg, disposition);
    }

    let req_id = resp_obj
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    // The body moves out of the parsed line rather than being serialized and parsed again.
    let body = val
        .get_mut("response")
        .and_then(|resp| resp.get_mut("body"))
        .map(Value::take)
        .unwrap_or_default();
    match codec.parse_batch_body(body, req_id) {
        Ok(chat_resp) => BatchRowOutcome::success(custom_id, chat_resp),
        Err(err) => BatchRowOutcome::failure(custom_id, err.to_string(), err.disposition()),
    }
}

/// The only completion window the OpenAI and Azure OpenAI Batch APIs accept.
#[cfg(feature = "openai")]
const OPENAI_BATCH_COMPLETION_WINDOW_HOURS: u32 = 24;

#[cfg(feature = "openai")]
fn openai_batch_capabilities() -> BatchCapabilities {
    let mut caps = BatchCapabilities::default();
    caps.supported = true;
    caps.supports_inline = true;
    caps.supports_file_upload = true;
    caps.min_items = Some(1);
    caps.max_items = Some(50_000);
    caps.max_bytes = Some(200 * 1024 * 1024);
    caps
}

#[cfg(feature = "openai")]
async fn openai_submit_batch<C: OpenAiBatchCodec>(
    codec: &C,
    ctx: &CallContext,
    req: BatchSubmitRequest,
) -> Result<BatchJob, LlmError> {
    let endpoint_id = codec.batch_endpoint_id();
    let caps = openai_batch_capabilities();
    preflight_batch_submit(ctx, &caps, endpoint_id, &req)?;
    let window = req
        .completion_window_hours
        .unwrap_or(OPENAI_BATCH_COMPLETION_WINDOW_HOURS);
    if window != OPENAI_BATCH_COMPLETION_WINDOW_HOURS {
        return Err(LlmError::invalid_request(format!(
            "OpenAI batches accept only a {OPENAI_BATCH_COMPLETION_WINDOW_HOURS}h completion \
             window (got {window}h)"
        )));
    }
    let boundary = format!(
        "connectllm-boundary-{}",
        sha256_hex(req.idempotency_key.as_bytes())
    );
    let mut multipart_body = multipart_header(&boundary, "batch_input.jsonl", 0);
    let start = multipart_body.len();
    let mut encode = |item: &BatchItem| {
        encode_openai_batch_jsonl_into(
            codec,
            ctx,
            std::slice::from_ref(item),
            &mut multipart_body,
        )?;
        if caps
            .max_bytes
            .is_some_and(|n| (multipart_body.len() - start) as u64 > n)
        {
            return Err(LlmError::invalid_request(
                "encoded OpenAI batch exceeds byte limit",
            ));
        }
        Ok(())
    };
    match &req.input {
        BatchInput::Inline { items } => {
            for item in items {
                encode(item)?;
            }
        }
        BatchInput::JsonlPath { path } => {
            encode_file_rows(path, &caps, endpoint_id, &req.model, encode).await?
        }
        _ => unreachable!("caught by preflight"),
    }
    finish_multipart(&mut multipart_body, &boundary);
    let files_url = codec.batch_resource_url("/files")?;
    let headers = vec![(
        "content-type".into(),
        format!("multipart/form-data; boundary={boundary}"),
    )];
    let (_, _, file_resp) = codec
        .batch_transport()
        .send_json(
            ctx,
            codec.batch_signer(),
            endpoint_id,
            Some(&req.model),
            &files_url,
            Method::POST,
            &headers,
            Some(multipart_body),
        )
        .await?;
    let file_val: Value = serde_json::from_slice(&file_resp).map_err(|err| {
        LlmError::invalid_request(format!("invalid OpenAI /files response: {err}"))
    })?;
    let file_id = file_val
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| LlmError::invalid_request("OpenAI /files upload response missing `id`"))?;

    let batch_body = json!({
        "input_file_id": file_id,
        "endpoint": codec.batch_line_url(),
        "completion_window": format!("{window}h"),
        "metadata": req.metadata,
    });
    let batches_url = codec.batch_resource_url("/batches")?;
    let batch_headers = vec![("x-idempotency-key".into(), req.idempotency_key.clone())];
    let (_, _, batch_resp) = codec
        .batch_transport()
        .send_json(
            ctx,
            codec.batch_signer(),
            endpoint_id,
            Some(&req.model),
            &batches_url,
            Method::POST,
            &batch_headers,
            Some(serde_json::to_vec(&batch_body).unwrap_or_default()),
        )
        .await?;
    parse_openai_batch_job(endpoint_id, &batch_resp)
}

#[cfg(feature = "openai")]
async fn openai_batch_request<C: OpenAiBatchCodec>(
    codec: &C,
    ctx: &CallContext,
    method: Method,
    relative_path: &str,
) -> Result<BatchJob, LlmError> {
    let url = codec.batch_resource_url(relative_path)?;
    let (_, _, resp) = codec
        .batch_transport()
        .send_json(
            ctx,
            codec.batch_signer(),
            codec.batch_endpoint_id(),
            None,
            &url,
            method,
            &[],
            None,
        )
        .await?;
    parse_openai_batch_job(codec.batch_endpoint_id(), &resp)
}

/// Streams the output file and then the error file. Every row must carry a distinct
/// `custom_id`, and at EOF the row count must match the job's: `total`, or for a cancelled job
/// (whose unfinished rows are dropped) `completed + failed`.
#[cfg(feature = "openai")]
async fn openai_stream_batch_results<C: OpenAiBatchCodec>(
    codec: &C,
    ctx: &CallContext,
    job_id: &str,
) -> Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError> {
    let job = openai_batch_request(codec, ctx, Method::GET, &format!("/batches/{job_id}")).await?;
    let expected = if job.state == BatchState::Cancelled {
        job.completed.saturating_add(job.failed)
    } else {
        job.total
    };
    let files: Vec<_> = [job.output_uri, job.error_uri]
        .into_iter()
        .flatten()
        .collect();
    if files.is_empty() {
        return Err(LlmError::invalid_request("batch has no result files yet"));
    }
    let codec = codec.clone();
    let ctx = ctx.clone();
    let stream = async_stream::try_stream! {
        let mut seen = HashSet::new();
        for id in files {
            if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b)) {
                Err(LlmError::transient("invalid batch file id"))?;
            }
            let url = codec.batch_resource_url(&format!("/files/{id}/content"))?;
            let (_, _, mut bytes) = codec
                .batch_transport()
                .send_stream(&ctx, codec.batch_signer(), codec.batch_endpoint_id(), None, &url, Method::GET, &[], None)
                .await?;
            let mut parser = JsonlParser::new();
            loop {
                let next = bytes.next().await.transpose()?;
                let lines = if let Some(chunk) = &next { parser.push_bytes(chunk)? } else { parser.finish()?.into_iter().collect() };
                for line in lines {
                    let row = parse_openai_batch_result_line(&codec, &line);
                    if row.custom_id.is_empty() || !seen.insert(row.custom_id.clone()) {
                        Err(LlmError::transient("missing or duplicate batch result ID"))?;
                    }
                    yield row;
                }
                if next.is_none() { break; }
            }
        }
        if expected > 0 && seen.len() as u64 != expected {
            Err(LlmError::transient("batch result count does not match submitted count"))?;
        }
    };
    Ok(Box::pin(stream) as BoxStream<'static, Result<BatchRowOutcome, LlmError>>)
}

/// Implements `BatchModel` for an OpenAI adapter through its [`OpenAiBatchCodec`].
#[cfg(feature = "openai")]
macro_rules! openai_batch_model {
    ($adapter:ty) => {
        impl BatchModel for $adapter {
            fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
                openai_batch_capabilities()
            }

            fn submit_batch<'a>(
                &'a self,
                ctx: &'a CallContext,
                req: BatchSubmitRequest,
            ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
                Box::pin(openai_submit_batch(self, ctx, req))
            }

            fn batch_status<'a>(
                &'a self,
                ctx: &'a CallContext,
                job_id: &'a str,
            ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
                Box::pin(async move {
                    openai_batch_request(self, ctx, Method::GET, &format!("/batches/{job_id}"))
                        .await
                })
            }

            fn cancel_batch<'a>(
                &'a self,
                ctx: &'a CallContext,
                job_id: &'a str,
            ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
                Box::pin(async move {
                    openai_batch_request(
                        self,
                        ctx,
                        Method::POST,
                        &format!("/batches/{job_id}/cancel"),
                    )
                    .await
                })
            }

            fn stream_batch_results<'a>(
                &'a self,
                ctx: &'a CallContext,
                job_id: &'a str,
            ) -> BoxFuture<
                'a,
                Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>,
            > {
                Box::pin(openai_stream_batch_results(self, ctx, job_id))
            }
        }
    };
}

#[cfg(feature = "openai")]
openai_batch_model!(OpenAiChatAdapter);
#[cfg(feature = "openai")]
openai_batch_model!(OpenResponsesAdapter);

// ---------------------------------------------------------------------------
// Local Disk-Backed Batch Spool (continuous-batching over local ChatModels)
// ---------------------------------------------------------------------------

/// A disk-backed batch runner over a local `ChatModel`, implementing `BatchModel`.
///
/// Each job gets a directory `{spool_dir}/{job_id}` holding `manifest.json` (the `BatchJob`) and
/// `results.jsonl` (one `BatchRowOutcome` per line, in completion order). Rows run as ordinary
/// chat calls, at most `max_concurrency` at a time; a row without a model uses the batch's
/// model. Each row gets its own call context: the submitting call's routing, degradation,
/// budget cap, retry setting and trace, with no deadline and the request ID `{job_id}-{row}`.
///
/// - Results are appended through one file handle per job. At checkpoints (whenever no row is
///   waiting to be written, and at least every 4,096 rows or 250 ms) the results file is
///   synced to disk and then the manifest is rewritten (written to a temporary file, synced,
///   renamed into place, and the directory synced). The manifest's counts therefore never
///   exceed the rows durably on disk, and `batch_status` reports progress as of the last
///   checkpoint.
/// - Submits are idempotent: a second submit with the same idempotency key returns the first
///   job, including across processes sharing the spool directory. The claim file is synced
///   before it is linked into place.
/// - A job runs on a background task owned by the spool, not by the submitting call, so
///   dropping the submit context does not cancel it; `cancel_batch` does. A cancel that
///   arrives after every row has finished leaves the job `Completed`.
/// - Jobs are not resumed after a crash, because a row's request may already have been sent and
///   billed. A job left running by a process that died is reconciled from its results file:
///   every row with a stored result counts as completed or failed by that result, a torn final
///   line is cut off, and the job is `Completed` if every row has a result, else `Failed` (or
///   `Cancelled` if a cancel was pending), with each row that has no result counted as failed.
/// - `stream_batch_results` on a job that is still running yields the rows written so far and
///   then ends with an `LlmError::Transient` error saying the results are partial.
/// - Job IDs are accepted only in the format the spool generates, so a caller-supplied ID can
///   never name a path outside the spool directory.
///
/// Rows hold the full responses on disk; the spool directory should be treated as containing
/// prompt outputs.
#[derive(Clone)]
pub struct LocalBatchSpool {
    endpoint_id: String,
    chat: Arc<dyn ChatModel>,
    spool_dir: PathBuf,
    max_concurrency: usize,
    active_cancels: Arc<Mutex<HashMap<String, CancellationToken>>>,
    job_locks: Arc<JobLocks>,
}

/// Locks that serialize manifest reads and writes per job: jobs hash onto a fixed set of
/// stripes, so a slow write on one job does not block status or cancel calls on most others.
struct JobLocks([Mutex<()>; JOB_LOCK_STRIPES]);

const JOB_LOCK_STRIPES: usize = 64;

impl JobLocks {
    fn new() -> Self {
        Self(std::array::from_fn(|_| Mutex::new(())))
    }

    async fn lock(&self, job_id: &str) -> tokio::sync::MutexGuard<'_, ()> {
        // FNV-1a: stable and cheap; the stripe only needs to spread job IDs.
        let hash = job_id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        self.0[(hash % JOB_LOCK_STRIPES as u64) as usize]
            .lock()
            .await
    }
}

/// A checkpoint is due after this many rows even while more are waiting.
const CHECKPOINT_ROWS: u64 = 4096;
/// A checkpoint is due after this long even while more rows are waiting.
const CHECKPOINT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);
/// The most rows written in one append.
const MAX_ROWS_PER_WRITE: usize = 1024;

impl LocalBatchSpool {
    /// A spool that runs rows on `chat`, stores jobs under `spool_dir` (created on first
    /// submit), and runs at most `max_concurrency` rows at a time (values below 1 become 1).
    /// `endpoint_id` is reported on jobs and in errors.
    pub fn new(
        endpoint_id: impl Into<String>,
        chat: Arc<dyn ChatModel>,
        spool_dir: impl Into<PathBuf>,
        max_concurrency: usize,
    ) -> Self {
        Self {
            endpoint_id: endpoint_id.into(),
            chat,
            spool_dir: spool_dir.into(),
            max_concurrency: max_concurrency.max(1),
            active_cancels: Arc::new(Mutex::new(HashMap::new())),
            job_locks: Arc::new(JobLocks::new()),
        }
    }

    /// Resolves a job directory, accepting only ids in the exact format `submit_batch`
    /// generates (`local_batch_<12 hex>_<digits>`), so a caller-supplied id can never name a
    /// path outside the spool directory.
    fn job_dir(&self, job_id: &str) -> Result<PathBuf, LlmError> {
        if !is_local_batch_job_id(job_id) {
            return Err(LlmError::InvalidRequest {
                message: format!("invalid local batch job id `{job_id}`"),
                provenance: Box::new(ErrorProvenance::for_endpoint(self.endpoint_id.clone())),
            });
        }
        Ok(self.spool_dir.join(job_id))
    }

    fn manifest_path(&self, job_id: &str) -> Result<PathBuf, LlmError> {
        Ok(self.job_dir(job_id)?.join("manifest.json"))
    }

    fn results_path(&self, job_id: &str) -> Result<PathBuf, LlmError> {
        Ok(self.job_dir(job_id)?.join("results.jsonl"))
    }

    /// Replaces `manifest.json` durably: the new content is written to a temporary file and
    /// synced, renamed into place, and the directory synced so the rename survives a crash.
    async fn write_manifest(dir: &Path, job: &BatchJob) -> Result<(), LlmError> {
        let bytes = serde_json::to_vec_pretty(job).map_err(|err| {
            LlmError::invalid_request(format!("failed serializing local batch manifest: {err}"))
        })?;
        let seq = MANIFEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = dir.to_path_buf();
        blocking(move || {
            let tmp_path = dir.join(format!("manifest.{seq}.json.tmp"));
            let written = write_synced(&tmp_path, &bytes).and_then(|()| {
                std::fs::rename(&tmp_path, dir.join("manifest.json"))?;
                sync_dir(&dir)
            });
            if written.is_err() {
                let _ = std::fs::remove_file(&tmp_path);
            }
            written
        })
        .await
        .map_err(|err| LlmError::transient(format!("failed writing local batch manifest: {err}")))
    }

    async fn read_manifest(&self, job_id: &str) -> Result<BatchJob, LlmError> {
        let path = self.manifest_path(job_id)?;
        let bytes = tokio::fs::read(&path).await.map_err(|err| {
            LlmError::invalid_request(format!("local batch job `{job_id}` not found: {err}"))
        })?;
        serde_json::from_slice(&bytes).map_err(|err| {
            LlmError::invalid_request(format!("corrupt local batch manifest `{job_id}`: {err}"))
        })
    }
}

/// Runs blocking file work off the async runtime.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(std::io::Error::other)?
}

/// Creates (or truncates) `path` with `bytes` and syncs it to disk.
fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Syncs a directory, so entries created, renamed or linked in it survive a crash. Only Unix
/// can open a directory to sync it; elsewhere this does nothing.
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Whether `file` is still the file at `path`: false once the path was removed or replaced, so
/// rows appended through the handle are no longer readable there. Always true off Unix, where
/// an open file cannot be removed.
fn is_same_file(file: &std::fs::File, path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (file.metadata(), std::fs::metadata(path)) {
            (Ok(open), Ok(named)) => open.dev() == named.dev() && open.ino() == named.ino(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (file, path);
        true
    }
}

/// Held for the lifetime of a runner. An OS lock is released even on process death.
fn runner_lock(dir: &Path) -> Result<Option<std::fs::File>, LlmError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("runner.lock"))
        .map_err(|e| LlmError::transient(e.to_string()))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(e) => Err(LlmError::transient(e.to_string())),
    }
}

/// Atomically creates `idem_file` containing `job_id` by hard-linking a fully written and
/// synced temp file, then syncs the directory. Fails with `AlreadyExists` when another submit
/// claimed the key first.
async fn claim_idempotency_file(
    idem_dir: &Path,
    idem_file: &Path,
    job_id: &str,
) -> std::io::Result<()> {
    let tmp = idem_dir.join(format!("{job_id}.claim.tmp"));
    let (idem_dir, idem_file, job_id) = (
        idem_dir.to_path_buf(),
        idem_file.to_path_buf(),
        job_id.to_string(),
    );
    blocking(move || {
        let linked = write_synced(&tmp, job_id.as_bytes())
            .and_then(|()| std::fs::hard_link(&tmp, &idem_file));
        let _ = std::fs::remove_file(&tmp);
        linked?;
        sync_dir(&idem_dir)
    })
    .await
}

/// Rows written (or failed) so far, by outcome.
#[derive(Clone, Copy, Default)]
struct RowCounts {
    completed: u64,
    failed: u64,
}

/// What a scan of a job's results file found: each row's outcome, and the length of the file up
/// to the last complete line.
struct ResultsScan {
    completed: HashSet<String>,
    failed: HashSet<String>,
    complete_len: u64,
    file_len: u64,
}

/// Reads a results file line by line. A final line without a newline is a torn write and is not
/// counted; neither is a line that does not parse.
fn scan_results(path: &Path) -> std::io::Result<ResultsScan> {
    use std::io::BufRead;
    let mut scan = ResultsScan {
        completed: HashSet::new(),
        failed: HashSet::new(),
        complete_len: 0,
        file_len: 0,
    };
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(scan),
        Err(err) => return Err(err),
    };
    let mut reader = std::io::BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        scan.file_len += n as u64;
        if line.last() != Some(&b'\n') {
            break;
        }
        scan.complete_len = scan.file_len;
        if let Ok(row) = serde_json::from_slice::<BatchRowOutcome>(&line) {
            if row.result.is_ok() {
                scan.failed.remove(&row.custom_id);
                scan.completed.insert(row.custom_id);
            } else if !scan.completed.contains(&row.custom_id) {
                scan.failed.insert(row.custom_id);
            }
        }
    }
    Ok(scan)
}

impl LocalBatchSpool {
    /// A damaged claim must not dispatch a replacement job. The previous attempt may have
    /// reached the provider even if its manifest is unreadable.
    async fn job_for_idempotency_file(&self, path: &Path) -> Result<Option<BatchJob>, LlmError> {
        let id = match tokio::fs::read_to_string(path).await {
            Ok(id) => id,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(LlmError::transient(format!(
                    "unreadable batch claim: {err}"
                )));
            }
        };
        let id = id.trim();
        let _lock = self.job_locks.lock(id).await;
        let job = self.read_manifest(id).await?;
        self.reconcile_orphan(job).await.map(Some)
    }

    /// Finishes a job that is still `Validating`/`InProgress`/`Cancelling`/`Finalizing` on disk
    /// but has no live runner holding the job lock, from what its results file holds: each row
    /// with a stored result counts by that result (a crash can leave rows written after the last
    /// checkpoint), and a torn final line is cut off. The job is `Completed` when every row has
    /// a result, else `Cancelled` if a cancel was pending, else `Failed`, with every row that
    /// has no result counted as failed. Jobs are not resumed, because a row's request may
    /// already have been sent and billed before the crash. Callers hold the job's lock.
    async fn reconcile_orphan(&self, mut job: BatchJob) -> Result<BatchJob, LlmError> {
        let running = |state: BatchState| {
            matches!(
                state,
                BatchState::Validating
                    | BatchState::InProgress
                    | BatchState::Cancelling
                    | BatchState::Finalizing
            )
        };
        let job_dir = self.job_dir(&job.id)?;
        if !running(job.state) {
            return Ok(job);
        }
        let Some(_lock) = runner_lock(&job_dir)? else {
            return Ok(job);
        };
        job = self.read_manifest(&job.id).await?;
        if !running(job.state) {
            return Ok(job);
        }
        let results = job_dir.join("results.jsonl");
        let scan = blocking(move || {
            let scan = scan_results(&results)?;
            if scan.file_len > scan.complete_len {
                let file = std::fs::OpenOptions::new().write(true).open(&results)?;
                file.set_len(scan.complete_len)?;
                file.sync_all()?;
            }
            Ok(scan)
        })
        .await
        .map_err(|err| LlmError::transient(format!("failed reading local batch results: {err}")))?;
        job.completed = job.completed.max(scan.completed.len() as u64);
        let stored = (scan.completed.len() + scan.failed.len()) as u64;
        job.state = if job.total > 0 && stored >= job.total {
            BatchState::Completed
        } else if job.state == BatchState::Cancelling {
            BatchState::Cancelled
        } else {
            BatchState::Failed
        };
        job.failed = job.total.saturating_sub(job.completed);
        Self::write_manifest(&job_dir, &job).await?;
        Ok(job)
    }

    async fn run_job(
        &self,
        job: BatchJob,
        job_dir: PathBuf,
        items: Vec<BatchItem>,
        row_ctx: CallContext,
        job_cancel: CancellationToken,
        default_model: String,
    ) {
        let sem = Arc::new(Semaphore::new(self.max_concurrency));
        let (row_tx, row_rx) = tokio::sync::mpsc::channel::<BatchRowOutcome>(1024);

        let chat = self.chat.clone();
        let cancel = job_cancel.clone();
        let job_id = job.id.clone();
        let producer = tokio::spawn(async move {
            let mut workers = tokio::task::JoinSet::new();
            let mut succeeded = true;
            for (index, item) in items.into_iter().enumerate() {
                if cancel.is_cancelled() {
                    break;
                }
                let permit = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    res = sem.clone().acquire_owned() => match res {
                        Ok(p) => p,
                        Err(_) => break,
                    },
                };
                let chat = chat.clone();
                let mut ctx = row_ctx.clone();
                ctx.request_id = format!("{job_id}-{index}");
                let tx = row_tx.clone();
                let fallback_model = default_model.clone();
                workers.spawn(async move {
                    let _permit = permit;
                    let mut chat_req = item.request;
                    if chat_req.model.is_empty() {
                        chat_req.model = fallback_model;
                    }
                    let outcome = match chat.chat(&ctx, chat_req).await {
                        Ok(resp) => BatchRowOutcome::success(item.custom_id, resp),
                        Err(err) => BatchRowOutcome::failure(
                            item.custom_id,
                            err.to_string(),
                            err.disposition(),
                        ),
                    };
                    let _ = tx.send(outcome).await;
                });
                while let Some(done) = workers.try_join_next() {
                    succeeded &= worker_finished(done);
                }
            }
            drop(row_tx);
            while let Some(done) = workers.join_next().await {
                succeeded &= worker_finished(done);
            }
            succeeded
        });

        let mut writer = ResultsWriter::open(
            job,
            job_dir.clone(),
            job_cancel.clone(),
            self.job_locks.clone(),
        )
        .await;
        writer.run(row_rx).await;
        let workers_ok = matches!(producer.await, Ok(true));
        let mut job = writer.finish();
        {
            let _lock = self.job_locks.lock(&job.id).await;
            let all_done = job.completed.saturating_add(job.failed) == job.total;
            job.state = if !workers_ok {
                job.failed = job.total.saturating_sub(job.completed);
                BatchState::Failed
            } else if all_done && (writer.cancelled_rows == 0 || !job_cancel.is_cancelled()) {
                // A cancel that arrives after the last row has finished cancels nothing.
                BatchState::Completed
            } else if job_cancel.is_cancelled() {
                BatchState::Cancelled
            } else {
                job.failed = job.total.saturating_sub(job.completed);
                BatchState::Failed
            };
            if let Err(error) = Self::write_manifest(&job_dir, &job).await {
                // After the runner lock drops, status will reconcile the unfinished manifest.
                tracing::error!(%error,job_id=%job.id,"failed finalizing local batch");
            }
        }

        self.active_cancels.lock().await.remove(&job.id);
    }
}

fn worker_finished(done: Result<(), tokio::task::JoinError>) -> bool {
    match done {
        Ok(()) => true,
        Err(error) => {
            tracing::error!(%error, "local batch worker failed");
            false
        }
    }
}

/// Appends a running job's rows to `results.jsonl` through one handle and checkpoints its
/// manifest; see [`LocalBatchSpool`] for when checkpoints happen.
struct ResultsWriter {
    job: BatchJob,
    job_dir: PathBuf,
    results_path: PathBuf,
    cancel: CancellationToken,
    locks: Arc<JobLocks>,
    /// `None` once the file could not be opened or written, or was removed or replaced: later
    /// rows are counted as failed without being stored.
    file: Option<Arc<std::fs::File>>,
    /// Counts in the last manifest a checkpoint wrote after syncing the rows behind them.
    durable: RowCounts,
    /// Rows counted since the last checkpoint started.
    since_checkpoint: u64,
    last_checkpoint: tokio::time::Instant,
    cancelled_rows: u64,
}

impl ResultsWriter {
    async fn open(
        job: BatchJob,
        job_dir: PathBuf,
        cancel: CancellationToken,
        locks: Arc<JobLocks>,
    ) -> Self {
        let results_path = job_dir.join("results.jsonl");
        let path = results_path.clone();
        let file = match blocking(move || {
            std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .map(Arc::new)
        })
        .await
        {
            Ok(file) => Some(file),
            Err(error) => {
                tracing::error!(%error, job_id = %job.id, "failed opening local batch results");
                None
            }
        };
        let durable = RowCounts {
            completed: job.completed,
            failed: job.failed,
        };
        Self {
            job,
            job_dir,
            results_path,
            cancel,
            locks,
            file,
            durable,
            since_checkpoint: 0,
            last_checkpoint: tokio::time::Instant::now(),
            cancelled_rows: 0,
        }
    }

    /// Writes rows as they arrive until every worker is done and the last checkpoint has
    /// covered every row.
    async fn run(&mut self, mut rows: tokio::sync::mpsc::Receiver<BatchRowOutcome>) {
        let mut batch = Vec::new();
        let mut closed = false;
        let mut dirty = false;
        let mut checkpoint: Option<tokio::task::JoinHandle<CheckpointResult>> = None;
        loop {
            if closed && !dirty && checkpoint.is_none() {
                break;
            }
            let wake = self.last_checkpoint + CHECKPOINT_INTERVAL;
            tokio::select! {
                biased;
                done = async { checkpoint.as_mut().expect("guarded").await }, if checkpoint.is_some() => {
                    checkpoint = None;
                    dirty |= self.checkpoint_finished(done);
                }
                row = rows.recv(), if !closed => match row {
                    Some(row) => {
                        batch.push(row);
                        while batch.len() < MAX_ROWS_PER_WRITE {
                            match rows.try_recv() {
                                Ok(row) => batch.push(row),
                                Err(_) => break,
                            }
                        }
                    }
                    None => closed = true,
                },
                _ = tokio::time::sleep_until(wake), if dirty && checkpoint.is_none() => {}
            }
            if !batch.is_empty() {
                self.write(std::mem::take(&mut batch)).await;
                dirty = true;
            }
            let due = closed
                || rows.is_empty()
                || self.since_checkpoint >= CHECKPOINT_ROWS
                || self.last_checkpoint.elapsed() >= CHECKPOINT_INTERVAL;
            if dirty && checkpoint.is_none() && due {
                checkpoint = Some(self.start_checkpoint());
                dirty = false;
            }
        }
    }

    /// Appends `batch` in one write and counts its rows; if the write fails, every row in it
    /// counts as failed and later rows are no longer stored.
    async fn write(&mut self, batch: Vec<BatchRowOutcome>) {
        let mut buf = Vec::with_capacity(batch.len() * 512);
        let mut counts = RowCounts::default();
        for row in &batch {
            match serde_json::to_writer(&mut buf, row) {
                Ok(()) => buf.push(b'\n'),
                Err(error) => {
                    tracing::error!(%error, job_id = %self.job.id, "failed encoding local batch row");
                    counts.failed += 1;
                    continue;
                }
            }
            if row.result.is_ok() {
                counts.completed += 1;
            } else {
                counts.failed += 1;
            }
            if row.error_disposition == Some(ErrorDisposition::Cancelled) {
                self.cancelled_rows += 1;
            }
        }
        let stored = match self.file.clone() {
            Some(file) => blocking(move || {
                use std::io::Write;
                (&*file).write_all(&buf)
            })
            .await
            .map_err(|error| {
                // A row that could not be stored is a failed row, never a silent loss.
                tracing::error!(%error, job_id = %self.job.id, "failed writing local batch rows");
                self.file = None;
            })
            .is_ok(),
            None => false,
        };
        if !stored {
            counts.failed += counts.completed;
            counts.completed = 0;
        }
        self.job.completed += counts.completed;
        self.job.failed += counts.failed;
        self.since_checkpoint += batch.len() as u64;
    }

    /// Syncs the rows written so far and then records their counts in the manifest, on a
    /// background task so rows keep being written meanwhile.
    fn start_checkpoint(&mut self) -> tokio::task::JoinHandle<CheckpointResult> {
        self.since_checkpoint = 0;
        self.last_checkpoint = tokio::time::Instant::now();
        let snapshot = self.job.clone();
        let file = self.file.clone();
        let results_path = self.results_path.clone();
        let job_dir = self.job_dir.clone();
        let cancel = self.cancel.clone();
        let locks = self.locks.clone();
        tokio::spawn(async move {
            if let Some(file) = file {
                let synced = blocking(move || {
                    file.sync_data()?;
                    Ok(is_same_file(&file, &results_path))
                })
                .await;
                match synced {
                    Ok(true) => {}
                    Ok(false) => return CheckpointResult::ResultsReplaced,
                    Err(error) => return CheckpointResult::SyncFailed(error.to_string()),
                }
            }
            let mut job = snapshot;
            let _lock = locks.lock(&job.id).await;
            if cancel.is_cancelled() && job.state == BatchState::InProgress {
                job.state = BatchState::Cancelling;
            }
            match LocalBatchSpool::write_manifest(&job_dir, &job).await {
                Ok(()) => CheckpointResult::Written(RowCounts {
                    completed: job.completed,
                    failed: job.failed,
                }),
                Err(error) => CheckpointResult::ManifestFailed(error.to_string()),
            }
        })
    }

    /// Applies a finished checkpoint; returns whether the manifest needs another one.
    fn checkpoint_finished(
        &mut self,
        done: Result<CheckpointResult, tokio::task::JoinError>,
    ) -> bool {
        match done {
            Ok(CheckpointResult::Written(counts)) => {
                self.durable = counts;
                false
            }
            Ok(CheckpointResult::ManifestFailed(error)) => {
                // Retried at the next checkpoint; the final write reports a lasting failure.
                tracing::error!(%error, job_id = %self.job.id, "failed writing local batch progress");
                false
            }
            Ok(failure @ (CheckpointResult::ResultsReplaced | CheckpointResult::SyncFailed(_))) => {
                // Rows since the last durable checkpoint may not be on disk: count them as
                // failed and stop storing rows.
                if let CheckpointResult::SyncFailed(error) = failure {
                    tracing::error!(%error, job_id = %self.job.id, "failed syncing local batch results");
                } else {
                    tracing::error!(job_id = %self.job.id, "local batch results file was removed or replaced");
                }
                self.file = None;
                let lost = self.job.completed.saturating_sub(self.durable.completed);
                self.job.completed -= lost;
                self.job.failed += lost;
                true
            }
            Err(error) => {
                tracing::error!(%error, job_id = %self.job.id, "local batch checkpoint task failed");
                true
            }
        }
    }

    fn finish(&self) -> BatchJob {
        self.job.clone()
    }
}

enum CheckpointResult {
    Written(RowCounts),
    ManifestFailed(String),
    SyncFailed(String),
    ResultsReplaced,
}

fn is_local_batch_job_id(job_id: &str) -> bool {
    let Some(rest) = job_id.strip_prefix("local_batch_") else {
        return false;
    };
    let Some((hash, nonce)) = rest.split_once('_') else {
        return false;
    };
    hash.len() == 12
        && hash.bytes().all(|b| b.is_ascii_hexdigit())
        && !nonce.is_empty()
        && nonce.len() <= 40
        && nonce.bytes().all(|b| b.is_ascii_digit())
}

/// An `io::Write` that feeds a SHA-256 digest, so a value can be hashed as it serializes.
struct DigestWriter(aws_lc_rs::digest::Context);

impl std::io::Write for DigestWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The hex SHA-256 of `value`'s JSON encoding, computed without buffering the encoding.
fn sha256_hex_of_json(value: &impl serde::Serialize) -> Result<String, LlmError> {
    let mut writer = DigestWriter(aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256));
    serde_json::to_writer(&mut writer, value)
        .map_err(|e| LlmError::invalid_request(e.to_string()))?;
    Ok(crate::crypto::hex_encode(writer.0.finish().as_ref()))
}

impl BatchModel for LocalBatchSpool {
    fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
        let mut caps = BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = true;
        caps.supports_file_upload = true;
        caps.min_items = Some(1);
        caps.zdr_compatible = true;
        caps
    }

    fn submit_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let mut req = req;
            if let BatchInput::JsonlPath { path } = &req.input {
                req.input = BatchInput::Inline {
                    items: load_jsonl_items(path, &req.model).await?,
                };
            }
            let caps = self.batch_capabilities(&req.model);
            preflight_batch_submit(ctx, &caps, &self.endpoint_id, &req)?;
            // The rows move into the job: the input is never held twice.
            let BatchInput::Inline { items } =
                std::mem::replace(&mut req.input, BatchInput::Inline { items: Vec::new() })
            else {
                unreachable!("caught by preflight")
            };

            let idem_dir = self.spool_dir.join("idempotency");
            tokio::fs::create_dir_all(&idem_dir).await.map_err(|err| {
                LlmError::transient(format!("failed creating spool idempotency dir: {err}"))
            })?;

            let idem_hash = sha256_hex(req.idempotency_key.as_bytes());
            let idem_file = idem_dir.join(format!("{idem_hash}.txt"));

            let digest = sha256_hex_of_json(&(&self.endpoint_id, &req.model, &items))?;
            let replay = |mut job: BatchJob| {
                if job.input_digest.as_ref() != Some(&digest) {
                    return Err(LlmError::invalid_request(
                        "idempotency key already bound to a different batch",
                    ));
                }
                job.reused = true;
                Ok(job)
            };
            if let Some(job) = self.job_for_idempotency_file(&idem_file).await? {
                return replay(job);
            }
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let seq = MANIFEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let job_id = format!("local_batch_{}_{nonce}{seq}", &idem_hash[..12]);
            let job_dir = self.job_dir(&job_id)?;
            tokio::fs::create_dir_all(&job_dir).await.map_err(|err| {
                LlmError::transient(format!("failed creating local batch job dir: {err}"))
            })?;

            let runner = runner_lock(&job_dir)?
                .ok_or_else(|| LlmError::transient("batch runner already active"))?;
            let total = items.len() as u64;
            let results_path = self.results_path(&job_id)?;
            let spool_dir = self.spool_dir.clone();
            let created = results_path.clone();
            blocking(move || {
                std::fs::File::create(&created)?.sync_all()?;
                // The job directory's own entry, so the job survives a crash.
                sync_dir(&spool_dir)
            })
            .await
            .map_err(|err| {
                LlmError::transient(format!("failed creating local batch results file: {err}"))
            })?;

            let mut initial_job = BatchJob::new(
                job_id.clone(),
                self.endpoint_id.clone(),
                BatchState::InProgress,
            );
            initial_job.total = total;
            initial_job.input_digest = Some(digest.clone());
            initial_job.output_uri = Some(results_path.display().to_string());
            Self::write_manifest(&job_dir, &initial_job).await?;

            // Claim the idempotency key only once the job's manifest exists, by hard-linking a
            // fully written file into place: the link either appears atomically with its
            // content or fails because a concurrent submit already claimed the key.
            if let Err(claim_err) = claim_idempotency_file(&idem_dir, &idem_file, &job_id).await {
                let _ = tokio::fs::remove_dir_all(&job_dir).await;
                if claim_err.kind() == std::io::ErrorKind::AlreadyExists
                    && let Some(job) = self.job_for_idempotency_file(&idem_file).await?
                {
                    return replay(job);
                }
                return Err(LlmError::transient(format!(
                    "failed recording local batch idempotency key: {claim_err}"
                )));
            }

            // The job belongs to the spool, not to the submitting call: dropping or cancelling
            // the submit context must not cancel it. `cancel_batch` cancels this token.
            let job_cancel = CancellationToken::new();

            self.active_cancels
                .lock()
                .await
                .insert(job_id.clone(), job_cancel.clone());

            let spool = self.clone();
            // Rows are their own calls: no deadline of the submitting call, and a request ID
            // per row (set by the runner).
            let mut row_ctx = ctx.clone().with_cancel(job_cancel.clone());
            row_ctx.deadline = None;
            row_ctx.request_id = String::new();
            let default_model = std::mem::take(&mut req.model);
            let job = initial_job.clone();
            tokio::spawn(async move {
                let _runner = runner;
                spool
                    .run_job(job, job_dir, items, row_ctx, job_cancel, default_model)
                    .await;
            });

            Ok(initial_job)
        })
    }

    fn batch_status<'a>(
        &'a self,
        _ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            self.job_dir(job_id)?;
            let _lock = self.job_locks.lock(job_id).await;
            let job = self.read_manifest(job_id).await?;
            self.reconcile_orphan(job).await
        })
    }

    fn cancel_batch<'a>(
        &'a self,
        _ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            self.job_dir(job_id)?;
            let _lock = self.job_locks.lock(job_id).await;
            let mut job = self
                .reconcile_orphan(self.read_manifest(job_id).await?)
                .await?;
            if matches!(job.state, BatchState::Validating | BatchState::InProgress) {
                let token = self
                    .active_cancels
                    .lock()
                    .await
                    .get(job_id)
                    .cloned()
                    .ok_or_else(|| {
                        LlmError::unsupported(
                            "cancellation from a non-owning local spool",
                            self.endpoint_id.clone(),
                            job_id,
                        )
                    })?;
                job.state = BatchState::Cancelling;
                Self::write_manifest(&self.job_dir(job_id)?, &job).await?;
                token.cancel();
            }
            Ok(job)
        })
    }

    /// The rows written so far, in completion order. For a job that is still running, the
    /// stream ends with an `LlmError::Transient` error after the last row, so partial results
    /// are never mistaken for complete ones.
    ///
    /// The job's `completed` count only ever covers rows already synced to the results file,
    /// so a file holding fewer succeeded rows than that has lost rows (it was truncated or
    /// replaced): the stream then ends with an `LlmError::Transient` error saying so instead
    /// of ending short.
    fn stream_batch_results<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>
    {
        Box::pin(async move {
            let results_path = self.results_path(job_id)?;
            let job = self.batch_status(ctx, job_id).await?;
            let running = matches!(
                job.state,
                BatchState::Validating
                    | BatchState::InProgress
                    | BatchState::Cancelling
                    | BatchState::Finalizing
            );
            let file = tokio::fs::File::open(&results_path).await.map_err(|err| {
                LlmError::invalid_request(format!(
                    "failed opening local batch results `{job_id}`: {err}"
                ))
            })?;
            let cancel = ctx.cancel.clone();
            let job_id = job_id.to_string();
            let committed = job.completed;
            let stream = async_stream::stream! {
                let mut reader = tokio::io::BufReader::new(file);
                let mut line = Vec::new();
                let mut succeeded = 0u64;
                loop {
                    line.clear();
                    let read = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            yield Err(LlmError::Cancelled);
                            return;
                        }
                        res = reader.read_until(b'\n', &mut line) => res,
                    };
                    match read {
                        Ok(0) => break,
                        // A running job's final line may still be mid-write.
                        Ok(_) if running && line.last() != Some(&b'\n') => break,
                        Ok(_) => {
                            if line.iter().all(u8::is_ascii_whitespace) {
                                continue;
                            }
                            match serde_json::from_slice::<BatchRowOutcome>(&line) {
                                Ok(outcome) => {
                                    succeeded += u64::from(outcome.result.is_ok());
                                    yield Ok(outcome);
                                }
                                Err(err) => yield Err(LlmError::invalid_request(format!("corrupt local batch outcome line: {err}"))),
                            }
                        }
                        Err(err) => {
                            yield Err(LlmError::transient(format!("error reading local batch results: {err}")));
                            return;
                        }
                    }
                }
                if succeeded < committed {
                    yield Err(LlmError::transient(format!(
                        "local batch job `{job_id}` results file holds {succeeded} succeeded rows \
                         but the job has recorded {committed}: rows are missing from the file"
                    )));
                    return;
                }
                if running {
                    yield Err(LlmError::transient(format!(
                        "local batch job `{job_id}` is still running: these results are partial"
                    )));
                }
            };
            Ok(Box::pin(stream) as BoxStream<'static, Result<BatchRowOutcome, LlmError>>)
        })
    }
}

#[cfg(any(feature = "vertex", feature = "bedrock"))]
pub(crate) mod staged {
    use super::*;
    use crate::client::TempJsonl;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn io(e: std::io::Error) -> LlmError {
        LlmError::transient(format!("batch spool: {e}"))
    }

    /// Where the rows of a staged upload come from.
    pub(crate) enum Rows<'a> {
        /// Rows already checked by [`preflight_batch_submit`].
        Items(&'a [BatchItem]),
        /// A JSONL file of `BatchItem`s, read and checked against `rules` one row at a time.
        /// A row without a model takes the submission's, as the client sets it on inline rows.
        File {
            path: &'a Path,
            rules: BatchRowRules<'a>,
        },
    }

    /// Encodes `rows` with `encode` into a private temporary JSONL file and stages it. A file
    /// input streams through: only the row being encoded is in memory.
    pub(crate) async fn upload(
        ctx: &CallContext,
        stager: &dyn connectllm_core::BlobStager,
        hint: &str,
        rows: Rows<'_>,
        limit: Option<u64>,
        encode: impl Fn(&BatchItem) -> Result<String, LlmError>,
    ) -> Result<String, LlmError> {
        let (path, file) = TempJsonl::create()?;
        let mut out = Encoded {
            writer: tokio::io::BufWriter::new(file),
            total: 0,
            limit,
            digest: aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256),
        };
        out.digest.update(hint.as_bytes());
        out.digest.update(&[0]);
        match rows {
            Rows::Items(items) => {
                for row in items {
                    if ctx.cancel.is_cancelled() {
                        return Err(LlmError::Cancelled);
                    }
                    out.push(encode(row)?).await?;
                }
            }
            Rows::File {
                path: input,
                mut rules,
            } => {
                let mut reader = crate::client::JsonlItemReader::open(input).await?;
                while let Some(mut row) = reader.next_item().await? {
                    if ctx.cancel.is_cancelled() {
                        return Err(LlmError::Cancelled);
                    }
                    rules.check(&row)?;
                    if row.request.model.is_empty() {
                        row.request.model = rules.model().to_string();
                    }
                    out.push(encode(&row)?).await?;
                }
                rules.finish()?;
            }
        }
        out.writer.flush().await.map_err(io)?;
        let Encoded { writer, digest, .. } = out;
        drop(writer);
        let target = sha256_hex(digest.finish().as_ref());
        stager.stage_jsonl(ctx, path.as_path(), &target).await
    }

    /// The encoded JSONL being written, its size so far and the digest that names the upload.
    struct Encoded {
        writer: tokio::io::BufWriter<tokio::fs::File>,
        total: u64,
        limit: Option<u64>,
        digest: aws_lc_rs::digest::Context,
    }

    impl Encoded {
        async fn push(&mut self, mut line: String) -> Result<(), LlmError> {
            line.push('\n');
            self.total = self.total.saturating_add(line.len() as u64);
            if self.limit.is_some_and(|n| self.total > n) {
                return Err(LlmError::invalid_request(
                    "encoded batch exceeds byte limit",
                ));
            }
            self.digest.update(line.as_bytes());
            self.writer.write_all(line.as_bytes()).await.map_err(io)
        }
    }

    /// Streams the rows of a staged batch output at `uri`.
    ///
    /// The output is listed first (`select` may drop shards, such as Vertex AI's incremental
    /// copies) and then read one shard at a time, so the first row is yielded before later
    /// shards are fetched. Every row must carry a distinct nonempty ID; at EOF the row count
    /// must equal `expected` when the provider reported one. A stager that cannot list falls
    /// back to downloading the whole output to a temporary file first.
    pub(crate) async fn results(
        ctx: &CallContext,
        stager: Arc<dyn connectllm_core::BlobStager>,
        uri: &str,
        expected: Option<u64>,
        select: impl FnOnce(Vec<String>) -> Vec<String>,
        parse: impl Fn(&str) -> BatchRowOutcome + Send + 'static,
    ) -> Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError> {
        let shards = match stager.list_jsonl(ctx, uri).await {
            Ok(shards) => select(shards),
            Err(LlmError::UnsupportedCapability { .. }) => {
                return downloaded_results(ctx, stager.as_ref(), uri, expected, parse).await;
            }
            Err(err) => return Err(err),
        };
        if shards.is_empty() {
            return Err(LlmError::transient("batch output has no JSONL shards"));
        }
        let ctx = ctx.clone();
        Ok(Box::pin(async_stream::try_stream! {
            let mut seen = HashSet::new();
            for shard in shards {
                let mut bytes = stager.read_object(&ctx, &shard).await?;
                let mut parser = crate::protocols::sse::JsonlParser::new();
                loop {
                    let next = futures_util::StreamExt::next(&mut bytes).await.transpose()?;
                    let rows = if let Some(chunk) = &next { parser.push_bytes(chunk)? } else { parser.finish()?.into_iter().collect() };
                    for line in rows {
                        let outcome = parse(&line);
                        if outcome.custom_id.is_empty() || !seen.insert(outcome.custom_id.clone()) {
                            Err(LlmError::transient("missing or duplicate batch result ID"))?;
                        }
                        yield outcome;
                    }
                    if next.is_none() { break; }
                }
            }
            if expected.is_some_and(|n| seen.len() as u64 != n) {
                Err(LlmError::transient("batch results do not match submitted count"))?;
            }
        }))
    }

    /// Reads a small provider file (such as a job manifest) of at most `limit` bytes.
    pub(crate) async fn read_small_object(
        ctx: &CallContext,
        stager: &dyn connectllm_core::BlobStager,
        uri: &str,
        limit: usize,
    ) -> Result<Vec<u8>, LlmError> {
        let mut body = stager.read_object(ctx, uri).await?;
        let mut out = Vec::new();
        while let Some(chunk) = futures_util::StreamExt::next(&mut body).await {
            let chunk = chunk?;
            if out.len() + chunk.len() > limit {
                return Err(LlmError::transient(format!(
                    "batch file `{uri}` exceeds {limit} bytes"
                )));
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    async fn downloaded_results(
        ctx: &CallContext,
        stager: &dyn connectllm_core::BlobStager,
        uri: &str,
        expected: Option<u64>,
        parse: impl Fn(&str) -> BatchRowOutcome + Send + 'static,
    ) -> Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError> {
        let path = TempJsonl::path()?;
        stager.download_jsonl(ctx, uri, path.as_path()).await?;
        let cancel = ctx.cancel.clone();
        Ok(Box::pin(async_stream::try_stream! {
            let path=path;
            let mut file=tokio::fs::File::open(path.as_path()).await.map_err(io)?;
            let mut seen=HashSet::new();
            let mut parser=crate::protocols::sse::JsonlParser::new();
            let mut buf=vec![0;64*1024];
            loop{
                if cancel.is_cancelled(){Err(LlmError::Cancelled)?;}
                let n=file.read(&mut buf).await.map_err(io)?;
                let rows=if n==0{parser.finish()?.into_iter().collect()}else{parser.push_bytes(&buf[..n])?};
                for line in rows{
                    let outcome=parse(&line);
                    if outcome.custom_id.is_empty()||!seen.insert(outcome.custom_id.clone()){Err(LlmError::transient("missing or duplicate batch result ID"))?;}
                    yield outcome;
                }
                if n==0{break;}
            }
            if expected.is_some_and(|n| seen.len() as u64 != n){Err(LlmError::transient("batch results do not match submitted count"))?;}
        }))
    }
}
