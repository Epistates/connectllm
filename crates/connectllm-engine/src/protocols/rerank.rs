use crate::protocols::json_body;
use crate::transport::{HttpTransport, RawHttpEndpoint, extract_request_id, forward_raw_transport};
use connectllm_core::{
    AuthSigner, BoxFuture, CallContext, ErrorProvenance, LlmError, RerankModel, RerankRequest,
    RerankResponse, RerankResult, ResponseMeta, Usage,
};
use http::Method;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;

/// HTTP rerank adapter for the common `{model, query, documents, top_n}` request shape used by
/// Cohere v2, Jina, Voyage, vLLM and Hugging Face TEI.
///
/// Posts to `{base_url}/rerank` by default (see [`with_rerank_path`](Self::with_rerank_path)) and
/// also implements raw pass-through.
#[derive(Clone)]
pub struct HttpRerankAdapter {
    endpoint_id: String,
    base_url: String,
    rerank_path: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
}

impl HttpRerankAdapter {
    /// Builds a rerank adapter for the service at `base_url` (including any version prefix, for
    /// example `https://api.cohere.com/v2`), reported as `endpoint_id` in errors and telemetry.
    ///
    /// Requests are signed by `signer`; the transport rejects any URL whose host the signer's
    /// host policy does not allow.
    pub fn new(
        endpoint_id: impl Into<String>,
        base_url: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        Self {
            endpoint_id: endpoint_id.into(),
            base_url: base_url.into(),
            rerank_path: "/rerank".to_string(),
            transport,
            signer,
        }
    }

    /// Replaces the request path appended to the base URL (default `/rerank`); a leading `/` is
    /// added when missing.
    pub fn with_rerank_path(mut self, path: impl Into<String>) -> Self {
        let raw = path.into();
        self.rerank_path = if raw.starts_with('/') {
            raw
        } else {
            format!("/{raw}")
        };
        self
    }

    pub(crate) fn build_request_body(&self, req: &RerankRequest) -> Value {
        let mut body = json!({
            "model": req.model,
            "query": req.query,
            "documents": req.documents,
        });
        if let Some(top_n) = req.top_n {
            body["top_n"] = json!(top_n);
        }
        body
    }

    pub(crate) fn parse_response(
        &self,
        model: &str,
        bytes: &[u8],
        provider_request_id: Option<String>,
        latency_ms: u64,
    ) -> Result<RerankResponse, LlmError> {
        let root: Value =
            serde_json::from_slice(bytes).map_err(|err| LlmError::InvalidRequest {
                message: format!(
                    "invalid rerank JSON response from `{}`: {err}",
                    self.endpoint_id
                ),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string()),
                ),
            })?;

        let items = if let Some(arr) = root.get("results").and_then(Value::as_array) {
            arr
        } else if let Some(arr) = root.get("data").and_then(Value::as_array) {
            arr
        } else if let Some(arr) = root.as_array() {
            arr
        } else {
            return Err(LlmError::InvalidRequest {
                message: format!(
                    "rerank response from `{}` missing `results`/`data` array",
                    self.endpoint_id
                ),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string()),
                ),
            });
        };

        let mut results = Vec::with_capacity(items.len());
        for (fallback_idx, item) in items.iter().enumerate() {
            let index = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(fallback_idx);
            let relevance_score = item
                .get("relevance_score")
                .or_else(|| item.get("score"))
                .and_then(Value::as_f64)
                .ok_or_else(|| LlmError::InvalidRequest {
                    message: "rerank item missing numeric `relevance_score`/`score`".into(),
                    provenance: Box::new(
                        ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                            .with_model(model.to_string()),
                    ),
                })? as f32;
            results.push(RerankResult {
                index,
                relevance_score,
            });
        }

        let usage = parse_rerank_usage(&root);
        Ok({
            let mut resp = RerankResponse::default();
            resp.results = results;
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "http_rerank".to_string();
                meta.resolved_model = model.to_string();
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = latency_ms;
                meta.attempt_count = 1;
                meta
            };
            resp
        })
    }

    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

fn parse_rerank_usage(root: &Value) -> Usage {
    let usage = root.get("usage");
    let meta_tokens = root
        .get("meta")
        .and_then(|m| m.get("billed_units"))
        .and_then(|b| b.get("input_tokens"))
        .and_then(Value::as_u64);
    let input_tokens = usage
        .and_then(|u| {
            u.get("prompt_tokens")
                .or_else(|| u.get("input_tokens"))
                .or_else(|| u.get("total_tokens"))
        })
        .and_then(Value::as_u64)
        .or(meta_tokens);
    let mut usage = Usage::default();
    usage.reported = input_tokens.is_some();
    usage.input_tokens = input_tokens.unwrap_or_default();
    usage
}

impl RerankModel for HttpRerankAdapter {
    fn rerank<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RerankRequest,
    ) -> BoxFuture<'a, Result<RerankResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let body = self.build_request_body(&req);
            let body_bytes = json_body(&body, "rerank request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, &self.rerank_path)?;
            let (_, headers, resp_bytes) = self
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
            let req_id = extract_request_id(&headers);
            self.parse_response(
                &req.model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
            )
        })
    }
}

forward_raw_transport!(HttpRerankAdapter);
