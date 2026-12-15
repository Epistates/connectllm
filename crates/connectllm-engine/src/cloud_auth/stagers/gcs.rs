//! The Google Cloud Storage blob stager.

use super::{
    DEFAULT_PART_SIZE, MIN_PART_SIZE, ObjectStore, directory_prefix, is_jsonl_object_key,
    is_output_shard, local_file_size, part_size_for, read_small_file, staged_object_key,
};
use crate::auth::{DynamicTokenSigner, TokenSource};
use crate::transport::{HttpTransport, percent_encode_path_segment};
use connectllm_core::{
    AuthSigner, BlobStager, BoxFuture, BoxStream, CallContext, LlmError, TrustedHostPolicy,
};
use http::Method;
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// Pure-Rust Google Cloud Storage [`BlobStager`] for Vertex AI Batch JSONL staging.
///
/// Uploads return a `gs://{bucket}/{key}` URI; unsafe hints are hashed before use. A file up to
/// the part size (64 MiB by default) goes up with the JSON API's media upload
/// (`/upload/storage/v1/b/{bucket}/o`); a larger one with the XML API's multipart upload
/// (`/{bucket}/{key}?uploads`), holding one part in memory at a time. Downloads accept a JSONL
/// object or an output directory, whose shards are read in key order.
#[derive(Clone)]
pub struct GcsBlobStager {
    bucket: String,
    prefix: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
    api_base_url: String,
    part_size: u64,
}

impl GcsBlobStager {
    /// A stager for `bucket` that authenticates with bearer tokens from `token_source`
    /// (cached for 50 minutes) and may send them only to `https://storage.googleapis.com`.
    pub fn new(
        bucket: impl Into<String>,
        transport: HttpTransport,
        token_source: Arc<dyn TokenSource>,
    ) -> Self {
        let signer = Arc::new(
            DynamicTokenSigner::bearer(
                token_source,
                TrustedHostPolicy::https_hosts(["storage.googleapis.com"]),
            )
            .with_ttl(Duration::from_secs(3000)),
        );
        Self::with_signer(bucket, transport, signer)
    }

    /// A stager for `bucket` that signs requests with `signer`, whose host policy must allow
    /// the GCS API host.
    pub fn with_signer(
        bucket: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        Self {
            bucket: bucket.into(),
            prefix: String::new(),
            transport,
            signer,
            api_base_url: "https://storage.googleapis.com".to_string(),
            part_size: DEFAULT_PART_SIZE,
        }
    }

    /// Puts uploaded objects under `prefix` (leading and trailing `/` are removed).
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into().trim_matches('/').to_string();
        self
    }

    /// Replaces the GCS API base URL (default `https://storage.googleapis.com`), for emulators
    /// and tests. A stager built with [`new`](Self::new) still allows only the default host,
    /// so pair this with [`with_signer`](Self::with_signer).
    pub fn with_api_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.api_base_url = base_url.into();
        self
    }

    /// Sets the multipart part size (default 64 MiB, at least 5 MiB): files up to it are
    /// uploaded in one request, larger ones in parts of this size. Peak upload memory is about
    /// one part.
    pub fn with_part_size(mut self, bytes: u64) -> Self {
        self.part_size = bytes.max(MIN_PART_SIZE);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_part_size_unchecked(mut self, bytes: u64) -> Self {
        self.part_size = bytes.max(1);
        self
    }

    fn store(&self) -> ObjectStore<'_> {
        ObjectStore {
            transport: &self.transport,
            signer: self.signer.as_ref(),
            endpoint: "gcp-gcs",
            content_sha256: false,
        }
    }

    fn base(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// The XML API URL of an object, for multipart uploads.
    fn xml_object_url(&self, key: &str) -> String {
        let encoded_key = key
            .split('/')
            .map(percent_encode_path_segment)
            .collect::<Vec<_>>()
            .join("/");
        format!(
            "{}/{}/{encoded_key}",
            self.base(),
            percent_encode_path_segment(&self.bucket)
        )
    }

    fn json_object_media_url(&self, bucket: &str, key: &str) -> String {
        format!(
            "{}/storage/v1/b/{}/o/{}?alt=media",
            self.base(),
            percent_encode_path_segment(bucket),
            percent_encode_path_segment(key)
        )
    }
}

fn parse_gs_uri(uri: &str) -> Result<(&str, &str), LlmError> {
    let rest = uri.strip_prefix("gs://").ok_or_else(|| {
        LlmError::invalid_request(format!("expected gs:// URI for GcsBlobStager, got `{uri}`"))
    })?;
    rest.split_once('/')
        .ok_or_else(|| LlmError::invalid_request(format!("GCS URI `{uri}` missing object key")))
}

impl BlobStager for GcsBlobStager {
    fn stage_jsonl<'a>(
        &'a self,
        ctx: &'a CallContext,
        local_path: &'a Path,
        target_hint: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>> {
        Box::pin(async move {
            let key = staged_object_key(&self.prefix, target_hint);
            let size = local_file_size(local_path).await?;
            if size > self.part_size {
                let part_size = part_size_for(size, self.part_size);
                self.store()
                    .multipart_upload(ctx, &self.xml_object_url(&key), local_path, size, part_size)
                    .await?;
            } else {
                let bytes = read_small_file(local_path, size).await?;
                let query = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("uploadType", "media")
                    .append_pair("name", &key)
                    .finish();
                let url = format!(
                    "{}/upload/storage/v1/b/{}/o?{query}",
                    self.base(),
                    percent_encode_path_segment(&self.bucket)
                );
                let headers = vec![("content-type".to_string(), "application/jsonl".to_string())];
                self.store()
                    .send(ctx, Method::POST, &url, headers, Some(bytes))
                    .await?;
            }
            Ok(format!("gs://{}/{key}", self.bucket))
        })
    }

    fn download_jsonl<'a>(
        &'a self,
        ctx: &'a CallContext,
        uri: &'a str,
        local_dest: &'a Path,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(super::download_listed(self, ctx, uri, local_dest))
    }

    fn list_jsonl<'a>(
        &'a self,
        ctx: &'a CallContext,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<Vec<String>, LlmError>> {
        Box::pin(async move {
            let (bucket, raw_key) = parse_gs_uri(uri)?;
            if is_jsonl_object_key(raw_key) {
                return Ok(vec![uri.to_string()]);
            }
            let prefix = directory_prefix(raw_key);
            let mut keys = std::collections::BTreeSet::new();
            let mut next = None::<String>;
            let mut tokens = std::collections::HashSet::new();
            loop {
                let query = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("prefix", &prefix)
                    .finish();
                let query = if let Some(t) = next.take() {
                    if !tokens.insert(t.clone()) {
                        return Err(LlmError::transient("repeated continuation token"));
                    }
                    format!("{query}&pageToken={}", percent_encode_path_segment(&t))
                } else {
                    query
                };
                let list_url = format!(
                    "{}/storage/v1/b/{}/o?{query}",
                    self.base(),
                    percent_encode_path_segment(bucket)
                );
                let (_, list_bytes) = self
                    .store()
                    .send(ctx, Method::GET, &list_url, Vec::new(), None)
                    .await?;
                let val: Value = serde_json::from_slice(&list_bytes).map_err(|err| {
                    LlmError::transient(format!("invalid GCS list response JSON: {err}"))
                })?;
                next = val
                    .get("nextPageToken")
                    .and_then(Value::as_str)
                    .map(String::from);
                if let Some(items) = val.get("items") {
                    for item in items
                        .as_array()
                        .ok_or_else(|| LlmError::transient("invalid GCS listing"))?
                    {
                        let name = item["name"]
                            .as_str()
                            .ok_or_else(|| LlmError::transient("missing GCS object name"))?;
                        if is_output_shard(&prefix, name) && !keys.insert(name.to_owned()) {
                            return Err(LlmError::transient("duplicate output shard"));
                        }
                    }
                }
                if next.is_none() {
                    break;
                }
            }
            if keys.is_empty() {
                return Err(LlmError::transient("batch prefix has no JSONL output"));
            }
            Ok(keys
                .into_iter()
                .map(|key| format!("gs://{bucket}/{key}"))
                .collect())
        })
    }

    fn read_object<'a>(
        &'a self,
        ctx: &'a CallContext,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<bytes::Bytes, LlmError>>, LlmError>> {
        Box::pin(async move {
            let (bucket, key) = parse_gs_uri(uri)?;
            self.store()
                .stream(ctx, &self.json_object_media_url(bucket, key))
                .await
        })
    }
}
