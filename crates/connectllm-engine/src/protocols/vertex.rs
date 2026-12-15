#[cfg(feature = "batch")]
use crate::batch::{BatchRowRules, preflight_batch_submit, staged::Rows};
#[cfg(feature = "batch")]
use crate::protocols::encode_resource_path;
use crate::protocols::gemini::{
    EmbeddingTaskEncoding, GeminiAdapter, gemini_model_path, normalize_gemini_model,
};
use crate::protocols::{
    MAX_DISCOVERY_PAGES, append_query_pair, check_discovery_cancelled, json_body,
};
use crate::transport::percent_encode_path_segment;
use crate::transport::{HttpTransport, RawHttpEndpoint, extract_request_id, forward_raw_transport};
use connectllm_core::{
    AuthSigner, BlobStager, BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest,
    ChatResponse, DiscoveredModel, EmbeddingModel, EmbeddingRequest, EmbeddingResponse,
    ErrorProvenance, LlmError, ModelCapabilities, ModelDiscovery, ResponseMeta, StreamEvent,
    TokenCountModel, TokenCountRequest, TokenCountResponse, Usage,
};
#[cfg(feature = "batch")]
use connectllm_core::{
    BatchCapabilities, BatchInput, BatchJob, BatchModel, BatchRowOutcome, BatchState,
    BatchSubmitRequest,
};
use http::Method;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;

/// Adapter for Gemini models on Google Vertex AI, authenticated with GCP credentials.
///
/// Chat and token counting use the Gemini codec against
/// `{api_root}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}`;
/// embeddings use that path's `:predict`. Discovery lists each configured publisher's models
/// (`/v1beta1/publishers/{publisher}/models`). Raw requests are relative to the API root. With
/// the `batch` feature it also implements `batchPredictionJobs`, which need a GCS blob stager
/// for inline or local-file input and for reading results.
#[derive(Clone)]
pub struct VertexAdapter {
    endpoint_id: String,
    project: String,
    location: String,
    api_root_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
    gemini: GeminiAdapter,
    /// Stages batch input and output files; only the `batch` feature reads it.
    #[cfg_attr(not(feature = "batch"), allow(dead_code))]
    stager: Option<Arc<dyn BlobStager>>,
    #[cfg(feature = "batch")]
    batch_zdr: bool,
    publishers: Vec<String>,
}

impl VertexAdapter {
    /// Builds an adapter for `project` in `location` (a region such as `us-central1`, or
    /// `global`), using the API root from [`default_api_root`](Self::default_api_root).
    ///
    /// Requests are signed by `signer`, normally a bearer signer fed by a GCP token source; the
    /// transport rejects any URL whose host the signer's host policy does not allow.
    pub fn new(
        endpoint_id: impl Into<String>,
        project: impl Into<String>,
        location: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        let endpoint_id = endpoint_id.into();
        let project = project.into();
        let location = location.into();
        let api_root_url = Self::default_api_root(&location);
        let publisher_base =
            format!("{api_root_url}/v1/projects/{project}/locations/{location}/publishers/google");
        let gemini = GeminiAdapter::new(
            endpoint_id.clone(),
            publisher_base,
            transport.clone(),
            signer.clone(),
        )
        .with_vertex_mode()
        .with_vertex_location(&location);
        Self {
            endpoint_id,
            project,
            location,
            api_root_url,
            transport,
            signer,
            gemini,
            stager: None,
            #[cfg(feature = "batch")]
            batch_zdr: false,
            publishers: vec!["google".to_string()],
        }
    }

    /// The Vertex AI API root for a location:
    ///
    /// - `global`: `https://aiplatform.googleapis.com`;
    /// - the `us` and `eu` multi-regions: the regional endpoints
    ///   `https://aiplatform.us.rep.googleapis.com` and `https://aiplatform.eu.rep.googleapis.com`
    ///   (request paths keep `locations/us` or `locations/eu`);
    /// - any other region: `https://{location}-aiplatform.googleapis.com`.
    ///
    /// Gemini 3 and later are served only on `global`, `us` and `eu`, so the multi-regions are
    /// the way to keep current models' data in the US or the EU.
    pub fn default_api_root(location: &str) -> String {
        match location {
            "global" => "https://aiplatform.googleapis.com".to_string(),
            "us" | "eu" => format!("https://aiplatform.{location}.rep.googleapis.com"),
            region => format!("https://{region}-aiplatform.googleapis.com"),
        }
    }

    /// Whether `location` is shaped like a Vertex AI location id (`global`, `us`, `eu` or a
    /// region such as `us-central1`): lowercase ASCII letters, digits and `-`. The location
    /// becomes part of the API host, so anything else could point requests and credentials at
    /// another host.
    pub fn is_valid_location(location: &str) -> bool {
        !location.is_empty()
            && !location.starts_with('-')
            && !location.ends_with('-')
            && location
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    }

    /// Sets the model publishers that discovery lists (default `["google"]`).
    ///
    /// Names are trimmed and empty names dropped; an empty result keeps the current list.
    /// Chat and embeddings always use the `google` publisher path.
    pub fn with_vertex_publishers(mut self, publishers: Vec<String>) -> Self {
        let filtered: Vec<String> = publishers
            .into_iter()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        if !filtered.is_empty() {
            self.publishers = filtered;
        }
        self
    }

    /// Replaces the API root (for example a Private Service Connect endpoint or a test server);
    /// a trailing `/` is removed. The signer's host policy must allow its host.
    pub fn with_base_url(mut self, api_root_url: impl Into<String>) -> Self {
        let root = api_root_url.into().trim_end_matches('/').to_string();
        let publisher_base = format!(
            "{root}/v1/projects/{}/locations/{}/publishers/google",
            self.project, self.location
        );
        self.api_root_url = root;
        self.gemini = self.gemini.with_base_url(publisher_base);
        self
    }

    /// Sets how many follow-up requests one chat call may make to continue a long Gemini
    /// response (default 16); see [`GeminiAdapter::with_max_continuations`].
    pub fn with_max_continuations(mut self, max: u32) -> Self {
        self.gemini = self.gemini.with_max_continuations(max);
        self
    }

    /// Resumes a stream that drops after a mid-stream checkpoint (off by default); see
    /// [`GeminiAdapter::with_stream_resume`].
    pub fn with_stream_resume(mut self, on: bool) -> Self {
        self.gemini = self.gemini.with_stream_resume(on);
        self
    }

    /// Sets the stager that uploads batch input to and downloads batch output from GCS.
    ///
    /// Only the `batch` feature reads it. Without a stager, batches must reference input
    /// already in GCS, and reading batch results fails with `LlmError::UnsupportedCapability`.
    pub fn with_blob_stager(mut self, stager: Arc<dyn BlobStager>) -> Self {
        self.stager = Some(stager);
        self
    }

    /// Attests that this deployment, including staging and logging, meets the operator's
    /// retention policy for batch processing. Disabled by default.
    #[cfg(feature = "batch")]
    pub fn with_batch_zdr(mut self, enabled: bool) -> Self {
        self.batch_zdr = enabled;
        self
    }

    #[cfg(all(
        test,
        feature = "hf-cache",
        feature = "openai",
        feature = "anthropic",
        feature = "local"
    ))]
    pub(crate) fn gemini(&self) -> &GeminiAdapter {
        &self.gemini
    }

    /// One batch input line. Vertex AI echoes a line's top-level `key` on its output row (rows
    /// come back in any order), so the row ID travels there.
    #[cfg(feature = "batch")]
    pub(crate) fn build_batch_jsonl_line(custom_id: &str, generate_body: Value) -> String {
        serde_json::to_string(&json!({
            "key": custom_id,
            "request": generate_body,
        }))
        .unwrap_or_default()
    }

    #[cfg(feature = "batch")]
    pub(crate) fn build_create_job_body(
        &self,
        model: &str,
        input_uri: &str,
        output_uri: &str,
        idempotency_key: &str,
    ) -> Value {
        let norm_model = crate::protocols::gemini::normalize_gemini_model(model);
        json!({
            "displayName": format!("connectllm-{idempotency_key}"),
            "model": format!("publishers/google/models/{norm_model}"),
            "inputConfig": {
                "instancesFormat": "jsonl",
                "gcsSource": { "uris": [input_uri] },
            },
            "outputConfig": {
                "predictionsFormat": "jsonl",
                "gcsDestination": { "outputUriPrefix": output_uri },
            },
        })
    }

    #[cfg(feature = "batch")]
    pub(crate) fn parse_batch_job_response(&self, bytes: &[u8]) -> Result<BatchJob, LlmError> {
        let val: Value = serde_json::from_slice(bytes).map_err(|err| {
            LlmError::invalid_request(format!("invalid Vertex batch job JSON: {err}"))
        })?;
        let id = val
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let state = match val.get("state").and_then(Value::as_str) {
            Some("JOB_STATE_QUEUED") | Some("JOB_STATE_PENDING") => BatchState::Validating,
            Some("JOB_STATE_RUNNING") | Some("JOB_STATE_UPDATING") => BatchState::InProgress,
            Some("JOB_STATE_SUCCEEDED") | Some("JOB_STATE_PARTIALLY_SUCCEEDED") => {
                BatchState::Completed
            }
            Some("JOB_STATE_FAILED") => BatchState::Failed,
            Some("JOB_STATE_CANCELLING") => BatchState::Cancelling,
            Some("JOB_STATE_CANCELLED") => BatchState::Cancelled,
            Some("JOB_STATE_EXPIRED") => BatchState::Expired,
            _ => BatchState::InProgress,
        };
        let output_uri = val
            .get("outputInfo")
            .and_then(|o| o.get("gcsOutputDirectory"))
            .or_else(|| {
                val.get("outputConfig")
                    .and_then(|o| o.get("gcsDestination"))
                    .and_then(|g| g.get("outputUriPrefix"))
            })
            .and_then(Value::as_str)
            .map(str::to_string);
        let stats = vertex_completion_stats(&val);
        Ok({
            let mut job = BatchJob::new(id, self.endpoint_id.clone(), state);
            job.output_uri = output_uri;
            if let Some(stats) = stats {
                job.total = stats.total();
                job.completed = stats.successful;
                job.failed = stats.failed.saturating_add(stats.incomplete);
            }
            job
        })
    }

    /// One output row. A row's ID is its echoed `key` (or `custom_id`, for jobs submitted
    /// before the ID moved to `key`). `status` is `""` on success and the error text on
    /// failure, which may embed the provider's JSON error; the older `{code, message}` object
    /// form is accepted too. A failed row's disposition comes from its HTTP or `google.rpc`
    /// code, so one failed row never halts the pipeline.
    #[cfg(feature = "batch")]
    pub(crate) fn parse_batch_output_line(&self, model: &str, line: &str) -> BatchRowOutcome {
        let Ok(mut val) = serde_json::from_str::<Value>(line) else {
            return BatchRowOutcome::failure(
                String::new(),
                format!("invalid Vertex batch output JSONL line: {line}"),
                connectllm_core::ErrorDisposition::HaltPipeline,
            );
        };
        let custom_id = val
            .get("key")
            .or_else(|| val.get("custom_id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        match val.get("status") {
            Some(Value::String(text)) if !text.trim().is_empty() => {
                let disposition = crate::batch::batch_row_disposition_from_text(text);
                return BatchRowOutcome::failure(custom_id, text.clone(), disposition);
            }
            Some(status @ Value::Object(_)) => {
                let code = status.get("code").and_then(Value::as_i64).unwrap_or(0);
                if code != 0 {
                    let msg = status
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("Vertex batch row failed")
                        .to_string();
                    let disposition = crate::batch::batch_row_disposition(
                        Some(code),
                        status.get("status").and_then(Value::as_str),
                    );
                    return BatchRowOutcome::failure(custom_id, msg, disposition);
                }
            }
            _ => {}
        }

        // The response moves out of the parsed line rather than being serialized and parsed
        // again.
        let response = val.get_mut("response").map(Value::take).unwrap_or_default();
        match self
            .gemini
            .parse_response_value(model, response, None, 0, Vec::new())
        {
            Ok(resp) => BatchRowOutcome::success(custom_id, resp),
            Err(err) => BatchRowOutcome::failure(custom_id, err.to_string(), err.disposition()),
        }
    }
    /// The requests for an embedding call, in input order:
    ///
    /// - `gemini-embedding-2`: one `:embedContent` per input, the task as a text prefix;
    /// - `gemini-embedding-001`: one `:predict` per input, the only form it accepts;
    /// - other models (`text-embedding-005`, ...): one `:predict` with every input.
    pub(crate) fn build_embed_requests(
        &self,
        req: &EmbeddingRequest,
    ) -> Result<Vec<(String, Value)>, LlmError> {
        let segment = gemini_model_path(&self.endpoint_id, &req.model)?;
        let model = normalize_gemini_model(&req.model);
        let task = EmbeddingTaskEncoding::for_model(model, req.task);
        let base = format!(
            "/v1/projects/{}/locations/{}/publishers/google/models/{segment}",
            self.project, self.location
        );
        if model.starts_with("gemini-embedding-2") {
            return Ok(req
                .inputs
                .iter()
                .map(|text| {
                    let mut body = json!({ "content": { "parts": [{ "text": task.text(text) }] } });
                    if let Some(dim) = req.dimensions {
                        body["embedContentConfig"] = json!({ "outputDimensionality": dim });
                    }
                    (format!("{base}:embedContent"), body)
                })
                .collect());
        }
        let predict = |texts: &[String]| {
            let instances: Vec<Value> = texts
                .iter()
                .map(|text| {
                    let mut item = json!({ "content": text });
                    if let Some(tt) = task.task_type {
                        item["task_type"] = Value::String(tt.into());
                    }
                    item
                })
                .collect();
            let mut body = json!({ "instances": instances });
            if let Some(dim) = req.dimensions {
                body["parameters"] = json!({ "outputDimensionality": dim });
            }
            (format!("{base}:predict"), body)
        };
        Ok(if model.starts_with("gemini-embedding-001") {
            req.inputs.chunks(1).map(predict).collect()
        } else {
            vec![predict(&req.inputs)]
        })
    }

    pub(crate) fn parse_embed_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
    ) -> Result<EmbeddingResponse, LlmError> {
        let fail = |usage| {
            super::embedding_failure(&self.endpoint_id, model, provider_request_id.clone(), usage)
        };
        let val: Value = serde_json::from_slice(body).map_err(|_| fail(Usage::default()))?;
        let (usage, embeddings) = if let Some(embedding) = val.get("embedding") {
            // `:embedContent` (gemini-embedding-2): one vector and `usageMetadata`.
            let usage = super::embedding_usage(
                val.pointer("/usageMetadata/promptTokenCount")
                    .and_then(Value::as_u64),
            );
            let vector =
                super::embedding_vector(&embedding["values"]).map_err(|_| fail(usage.clone()))?;
            (usage, vec![vector])
        } else {
            let preds = val["predictions"]
                .as_array()
                .ok_or_else(|| fail(Usage::default()))?;
            let objects = preds.iter().map(|p| p.get("embeddings").unwrap_or(p));
            let usage = super::embedding_usage(objects.clone().try_fold(0u64, |n, obj| {
                obj.pointer("/statistics/token_count")
                    .and_then(Value::as_u64)
                    .map(|t| n.saturating_add(t))
            }));
            let embeddings = objects
                .map(|obj| super::embedding_vector(&obj["values"]))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| fail(usage.clone()))?;
            (usage, embeddings)
        };
        super::validate_embeddings(&embeddings, None, None).map_err(|_| fail(usage.clone()))?;
        Ok({
            let mut resp = EmbeddingResponse::default();
            resp.dimensions = embeddings[0].len() as u32;
            resp.embeddings = embeddings;
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "vertex_generate".into();
                meta.resolved_model = model.to_string();
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta
            };
            resp
        })
    }
}

impl ChatModel for VertexAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.gemini.capabilities(model).map(|mut c| {
            c.zdr = false;
            #[cfg(feature = "batch")]
            {
                c.batch = self.batch_capabilities(model);
            }
            c
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        self.gemini.chat(ctx, req)
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        self.gemini.chat_stream(ctx, req)
    }
}

/// How many embedding requests one Vertex call keeps in flight when it sends one per input.
const EMBED_CONCURRENCY: usize = 8;

impl VertexAdapter {
    async fn embed_one(
        &self,
        ctx: &CallContext,
        model: &str,
        path: String,
        body: Value,
    ) -> Result<EmbeddingResponse, LlmError> {
        let started = std::time::Instant::now();
        let body_bytes = json_body(&body, "Vertex embedding request")?;
        let url = HttpTransport::join_endpoint_url(&self.api_root_url, &path)?;
        let (_, headers, resp_bytes) = self
            .transport
            .send_json(
                ctx,
                self.signer.as_ref(),
                &self.endpoint_id,
                Some(model),
                &url,
                Method::POST,
                &[],
                Some(body_bytes),
            )
            .await?;
        self.parse_embed_response(
            model,
            &resp_bytes,
            extract_request_id(&headers),
            started.elapsed().as_millis() as u64,
        )
    }
}

impl EmbeddingModel for VertexAdapter {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            use futures_util::{StreamExt, TryStreamExt};
            let started = std::time::Instant::now();
            let model = normalize_gemini_model(&req.model);
            let requests = self.build_embed_requests(&req)?;
            // Models that take one input per request are fanned out with bounded
            // concurrency; `buffered` keeps the responses in input order.
            let parts: Vec<EmbeddingResponse> = futures_util::stream::iter(requests)
                .map(|(path, body)| self.embed_one(ctx, model, path, body))
                .buffered(EMBED_CONCURRENCY)
                .try_collect()
                .await?;
            let mut parts = parts.into_iter();
            let mut result = parts.next().ok_or_else(|| {
                super::embedding_failure(&self.endpoint_id, model, None, Usage::default())
            })?;
            for part in parts {
                result.embeddings.extend(part.embeddings);
                result.usage.input_tokens = result
                    .usage
                    .input_tokens
                    .saturating_add(part.usage.input_tokens);
                result.usage.reported &= part.usage.reported;
            }
            result.meta.total_latency_ms = started.elapsed().as_millis() as u64;
            super::check_embedding_response(&result, req.inputs.len(), req.dimensions)?;
            Ok(result)
        })
    }
}

#[cfg(feature = "batch")]
impl BatchModel for VertexAdapter {
    fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
        let mut caps = BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = self.stager.is_some();
        caps.supports_file_upload = self.stager.is_some();
        caps.supports_external_uri = true;
        caps.zdr_compatible = self.batch_zdr;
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

            let (input_uri, output_uri) = match &req.input {
                BatchInput::ExternalUri {
                    input_uri,
                    output_uri,
                } => (input_uri.clone(), output_uri.clone()),
                input @ (BatchInput::Inline { .. } | BatchInput::JsonlPath { .. }) => {
                    let stager = self.stager.as_ref().ok_or_else(|| {
                        LlmError::unsupported(
                            "Vertex staged batch without BlobStager",
                            self.endpoint_id.clone(),
                            req.model.clone(),
                        )
                    })?;
                    let in_uri = crate::batch::staged::upload(
                        ctx,
                        stager.as_ref(),
                        &req.idempotency_key,
                        match input {
                            BatchInput::Inline { items } => Rows::Items(items),
                            BatchInput::JsonlPath { path } => Rows::File {
                                path,
                                rules: BatchRowRules::new(&caps, &self.endpoint_id, &req.model),
                            },
                            _ => unreachable!("matched above"),
                        },
                        caps.max_bytes,
                        |item| {
                            let (body, _) = self.gemini.build_request_body(ctx, &item.request)?;
                            Ok(Self::build_batch_jsonl_line(&item.custom_id, body))
                        },
                    )
                    .await?;
                    let out_uri = format!("{}-out/", in_uri.trim_end_matches(".jsonl"));
                    (in_uri, out_uri)
                }
                _ => unreachable!("caught by preflight"),
            };

            let body = self.build_create_job_body(
                &req.model,
                &input_uri,
                &output_uri,
                &req.idempotency_key,
            );
            let body_bytes = serde_json::to_vec(&body).unwrap_or_default();
            let path = format!(
                "/v1/projects/{}/locations/{}/batchPredictionJobs",
                self.project, self.location
            );
            let url = HttpTransport::join_endpoint_url(&self.api_root_url, &path)?;
            let (_, _, resp) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &[],
                    Some(body_bytes),
                )
                .await?;
            self.parse_batch_job_response(&resp)
        })
    }

    fn batch_status<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let path = vertex_job_path(&self.endpoint_id, job_id)?;
            let url = HttpTransport::join_endpoint_url(&self.api_root_url, &path)?;
            let (_, _, resp) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::GET,
                    &[],
                    None,
                )
                .await?;
            self.parse_batch_job_response(&resp)
        })
    }

    fn cancel_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let path = format!("{}:cancel", vertex_job_path(&self.endpoint_id, job_id)?);
            let url = HttpTransport::join_endpoint_url(&self.api_root_url, &path)?;
            self.transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::POST,
                    &[],
                    None,
                )
                .await?;
            self.batch_status(ctx, job_id).await
        })
    }

    fn stream_batch_results<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>
    {
        Box::pin(async move {
            let stager = self.stager.as_ref().ok_or_else(|| {
                LlmError::unsupported(
                    "Vertex stream_batch_results requires BlobStager",
                    self.endpoint_id.clone(),
                    "",
                )
            })?;
            let path = vertex_job_path(&self.endpoint_id, job_id)?;
            let url = HttpTransport::join_endpoint_url(&self.api_root_url, &path)?;
            let (_, _, resp) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::GET,
                    &[],
                    None,
                )
                .await?;
            let job = self.parse_batch_job_response(&resp)?;
            let output_uri = job.output_uri.ok_or_else(|| {
                LlmError::invalid_request(format!("Vertex batch job `{job_id}` has no output_uri"))
            })?;
            // Rows that never ran (`incompleteCount`) have no output line.
            let expected = serde_json::from_slice::<Value>(&resp)
                .ok()
                .and_then(|val| vertex_completion_stats(&val))
                .map(|stats| stats.successful.saturating_add(stats.failed));
            let adapter = self.clone();
            crate::batch::staged::results(
                ctx,
                stager.clone(),
                &output_uri,
                expected,
                select_vertex_output_shards,
                move |line| adapter.parse_batch_output_line("vertex", line),
            )
            .await
        })
    }
}

/// A batch prediction job's `completionStats`. Counts are int64, which JSON carries as strings.
#[cfg(feature = "batch")]
struct VertexCompletionStats {
    successful: u64,
    failed: u64,
    incomplete: u64,
}

#[cfg(feature = "batch")]
impl VertexCompletionStats {
    fn total(&self) -> u64 {
        self.successful
            .saturating_add(self.failed)
            .saturating_add(self.incomplete)
    }
}

#[cfg(feature = "batch")]
fn vertex_completion_stats(job: &Value) -> Option<VertexCompletionStats> {
    let stats = job.get("completionStats")?;
    let count = |name: &str| match stats.get(name) {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0),
        _ => 0,
    };
    Some(VertexCompletionStats {
        successful: count("successfulCount"),
        failed: count("failedCount"),
        incomplete: count("incompleteCount"),
    })
}

/// Vertex AI writes `predictions.jsonl` (under `prediction-model-<time>/`) when a job finishes,
/// and while it runs it also writes chunks under `incremental_predictions/` that repeat rows of
/// the final file. Read the chunks only when there is no final output yet (a job that is still
/// running or was stopped), so no row is counted twice.
#[cfg(feature = "batch")]
fn select_vertex_output_shards(shards: Vec<String>) -> Vec<String> {
    let incremental = |uri: &String| uri.contains("/incremental_predictions/");
    if shards.iter().any(|uri| !incremental(uri)) {
        shards.into_iter().filter(|uri| !incremental(uri)).collect()
    } else {
        shards
    }
}

impl VertexAdapter {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.api_root_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

impl TokenCountModel for VertexAdapter {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        self.gemini.count_tokens(ctx, req)
    }
}

forward_raw_transport!(VertexAdapter);

pub(crate) fn parse_vertex_publisher_models_response(
    endpoint_id: &str,
    publisher: &str,
    body: &[u8],
) -> Result<(Vec<DiscoveredModel>, Option<String>), LlmError> {
    let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::Transient {
        message: format!("invalid Vertex publisher models JSON: {err}"),
        provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
    })?;

    let items = val
        .get("publisherModels")
        .and_then(|d| d.as_array())
        .ok_or_else(|| LlmError::Transient {
            message: "Vertex publisher models response missing `publisherModels` array".into(),
            provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
        })?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(raw_name) = item
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let id = if publisher == "google" {
            raw_name
                .rsplit_once("/models/")
                .map(|(_, tail)| tail)
                .unwrap_or_else(|| normalize_gemini_model(raw_name))
                .to_string()
        } else {
            raw_name.to_string()
        };
        if id.is_empty() {
            continue;
        }
        let lower = id.to_ascii_lowercase();
        let is_embed = lower.contains("embedding") || lower.contains("gecko");
        let display_name = item
            .get("versionId")
            .and_then(|v| v.as_str())
            .map(|ver| format!("{id} ({ver})"));

        out.push({
            let mut model = DiscoveredModel::default();
            model.id = id;
            model.display_name = display_name;
            model.owned_by = Some(publisher.to_string());
            model.supports_chat = !is_embed;
            model.supports_embeddings = is_embed;
            model
        });
    }

    let next_page = val
        .get("nextPageToken")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    Ok((out, next_page))
}

impl VertexAdapter {
    async fn list_publisher_models(
        &self,
        ctx: &CallContext,
        publisher: &str,
    ) -> Result<Vec<DiscoveredModel>, LlmError> {
        let encoded_pub = percent_encode_path_segment(publisher);
        let base_url = format!(
            "{}/v1beta1/publishers/{encoded_pub}/models",
            self.api_root_url.trim_end_matches('/')
        );
        let first_url = append_query_pair(&base_url, "pageSize", "100")?;
        let mut all = Vec::new();
        let mut seen_tokens = HashSet::new();
        let mut page_token: Option<String> = None;

        for _ in 0..MAX_DISCOVERY_PAGES {
            check_discovery_cancelled(ctx)?;
            let url = match &page_token {
                Some(tok) => append_query_pair(&first_url, "pageToken", tok)?,
                None => first_url.clone(),
            };
            let resp = self
                .transport
                .send_json(
                    ctx,
                    &*self.signer,
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::GET,
                    &[],
                    None,
                )
                .await;
            let (_status, _headers, bytes) = match resp {
                Ok(ok) => ok,
                Err(err)
                    if err
                        .provenance()
                        .and_then(|p| p.http_status)
                        .is_some_and(|s| s == 404) =>
                {
                    return Ok(all);
                }
                Err(err) => return Err(err),
            };
            let (models, next) =
                parse_vertex_publisher_models_response(&self.endpoint_id, publisher, &bytes)?;
            all.extend(models);
            match next {
                Some(tok) if seen_tokens.insert(tok.clone()) => page_token = Some(tok),
                _ => break,
            }
        }
        Ok(all)
    }
}

impl ModelDiscovery for VertexAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            let mut all = Vec::new();
            for publisher in &self.publishers {
                let models = self.list_publisher_models(ctx, publisher).await?;
                all.extend(models);
            }
            Ok(all)
        })
    }
}

/// `/v1/{job name}` for a Vertex batch job name such as
/// `projects/p/locations/l/batchPredictionJobs/123`, each segment validated and percent-encoded.
#[cfg(feature = "batch")]
fn vertex_job_path(endpoint: &str, job_id: &str) -> Result<String, LlmError> {
    let name = job_id.trim().trim_start_matches('/');
    let name = name.strip_prefix("v1/").unwrap_or(name);
    Ok(format!("/v1/{}", encode_resource_path(endpoint, name)?))
}
