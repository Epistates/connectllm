//! The Amazon S3 blob stager.

use super::{
    DEFAULT_PART_SIZE, MIN_PART_SIZE, ObjectStore, directory_prefix, is_jsonl_object_key,
    is_output_shard, local_file_size, part_size_for, read_small_file, staged_object_key,
};
use crate::cloud_auth::aws::{AwsCredentialsProvider, AwsSigV4Signer};
use crate::transport::{HttpTransport, percent_encode_path_segment};
use connectllm_core::{BlobStager, BoxFuture, BoxStream, CallContext, LlmError, TrustedHostPolicy};
use http::Method;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

/// Object keys from an S3 `ListObjectsV2` XML response (`<ListBucketResult>`), in order.
#[cfg(test)]
fn parse_s3_list_keys(xml: &[u8]) -> Result<Vec<String>, LlmError> {
    Ok(parse_page(xml)?.0)
}
fn parse_page(xml: &[u8]) -> Result<(Vec<String>, Option<String>), LlmError> {
    #[derive(Deserialize)]
    struct ListBucketResult {
        #[serde(rename = "Contents", default)]
        contents: Vec<S3Object>,
        #[serde(rename = "NextContinuationToken")]
        next: Option<String>,
        #[serde(rename = "IsTruncated", default)]
        truncated: bool,
    }
    #[derive(Deserialize)]
    struct S3Object {
        #[serde(rename = "Key")]
        key: String,
    }
    let parsed: ListBucketResult = quick_xml::de::from_str(&String::from_utf8_lossy(xml))
        .map_err(|err| LlmError::transient(format!("invalid S3 list response XML: {err}")))?;
    if parsed.truncated && parsed.next.is_none() {
        return Err(LlmError::transient(
            "truncated S3 listing without continuation token",
        ));
    }
    Ok((
        parsed
            .contents
            .into_iter()
            .map(|object| object.key)
            .collect(),
        parsed.next,
    ))
}

/// Pure-Rust Amazon S3 [`BlobStager`] for AWS Bedrock Batch JSONL input/output staging.
///
/// Uploads go to the virtual-hosted URL `https://{bucket}.s3.{region}.amazonaws.com/{key}` and
/// return an `s3://{bucket}/{key}` URI; unsafe target hints are hashed. A file up to the part
/// size (64 MiB by default) is one SigV4-signed `PUT`; a larger one is a multipart upload,
/// holding one part in memory at a time. Each request signs the SHA-256 of its body, which the
/// stager computes, so the body is never copied for signing. Downloads accept a JSONL object or
/// an output directory, whose shards are read in key order.
#[derive(Clone)]
pub struct S3BlobStager {
    bucket: String,
    region: String,
    prefix: String,
    transport: HttpTransport,
    creds_provider: Arc<dyn AwsCredentialsProvider>,
    endpoint_base_url: Option<String>,
    part_size: u64,
}

impl S3BlobStager {
    /// A stager for `bucket` in `region`, signing requests with credentials from
    /// `creds_provider`.
    pub fn new(
        bucket: impl Into<String>,
        region: impl Into<String>,
        transport: HttpTransport,
        creds_provider: Arc<dyn AwsCredentialsProvider>,
    ) -> Self {
        Self {
            bucket: bucket.into(),
            region: region.into(),
            prefix: String::new(),
            transport,
            creds_provider,
            endpoint_base_url: None,
            part_size: DEFAULT_PART_SIZE,
        }
    }

    /// Puts uploaded objects under `prefix` (leading and trailing `/` are removed).
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into().trim_matches('/').to_string();
        self
    }

    /// Uses path-style URLs under `base_url` (`{base_url}/{bucket}/{key}`) instead of the AWS
    /// virtual-hosted host, for S3-compatible stores and tests. The override is trusted: its
    /// host becomes the one allowed for signed requests.
    pub fn with_endpoint_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.endpoint_base_url = Some(base_url.into());
        self
    }

    /// Sets the multipart part size (default 64 MiB, at least 5 MiB): files up to it are
    /// uploaded in one `PUT`, larger ones in parts of this size (raised as needed to stay
    /// within 10,000 parts). Peak upload memory is about one part.
    pub fn with_part_size(mut self, bytes: u64) -> Self {
        self.part_size = bytes.max(MIN_PART_SIZE);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_part_size_unchecked(mut self, bytes: u64) -> Self {
        self.part_size = bytes.max(1);
        self
    }

    fn signer(&self, policy: TrustedHostPolicy) -> AwsSigV4Signer {
        AwsSigV4Signer::new(&self.region, "s3", self.creds_provider.clone(), policy)
            .with_payload_hash_from_header()
    }

    fn object_url_and_policy(
        &self,
        bucket: &str,
        key: &str,
    ) -> Result<(String, TrustedHostPolicy), LlmError> {
        let encoded_key = key
            .split('/')
            .map(percent_encode_path_segment)
            .collect::<Vec<_>>()
            .join("/");
        if let Some(base) = &self.endpoint_base_url {
            let trimmed = base.trim_end_matches('/');
            let url = if encoded_key.is_empty() {
                format!("{trimmed}/{}", percent_encode_path_segment(bucket))
            } else {
                format!(
                    "{trimmed}/{}/{}",
                    percent_encode_path_segment(bucket),
                    encoded_key
                )
            };
            let policy = TrustedHostPolicy::for_base_url(&url)?;
            Ok((url, policy))
        } else {
            let host = format!("{bucket}.s3.{}.amazonaws.com", self.region);
            let url = if encoded_key.is_empty() {
                format!("https://{host}/")
            } else {
                format!("https://{host}/{encoded_key}")
            };
            Ok((url, TrustedHostPolicy::https_hosts([host])))
        }
    }
}

fn parse_s3_uri(uri: &str) -> Result<(&str, &str), LlmError> {
    let rest = uri.strip_prefix("s3://").ok_or_else(|| {
        LlmError::invalid_request(format!("expected s3:// URI for S3BlobStager, got `{uri}`"))
    })?;
    rest.split_once('/')
        .ok_or_else(|| LlmError::invalid_request(format!("S3 URI `{uri}` missing object key")))
}

impl BlobStager for S3BlobStager {
    fn stage_jsonl<'a>(
        &'a self,
        ctx: &'a CallContext,
        local_path: &'a Path,
        target_hint: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>> {
        Box::pin(async move {
            let key = staged_object_key(&self.prefix, target_hint);
            let (url, policy) = self.object_url_and_policy(&self.bucket, &key)?;
            let signer = self.signer(policy);
            let store = ObjectStore {
                transport: &self.transport,
                signer: &signer,
                endpoint: "aws-s3",
                content_sha256: true,
            };
            let size = local_file_size(local_path).await?;
            if size > self.part_size {
                let part_size = part_size_for(size, self.part_size);
                store
                    .multipart_upload(ctx, &url, local_path, size, part_size)
                    .await?;
            } else {
                let bytes = read_small_file(local_path, size).await?;
                let headers = vec![("content-type".to_string(), "application/jsonl".to_string())];
                store
                    .send(ctx, Method::PUT, &url, headers, Some(bytes))
                    .await?;
            }
            Ok(format!("s3://{}/{key}", self.bucket))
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
            let (bucket, raw_key) = parse_s3_uri(uri)?;
            if is_jsonl_object_key(raw_key) {
                return Ok(vec![uri.to_string()]);
            }
            let prefix = directory_prefix(raw_key);
            let (base_url, policy) = self.object_url_and_policy(bucket, "")?;
            let signer = self.signer(policy);
            let store = ObjectStore {
                transport: &self.transport,
                signer: &signer,
                endpoint: "aws-s3",
                content_sha256: true,
            };
            let mut keys = std::collections::BTreeSet::new();
            let mut next = None::<String>;
            let mut tokens = std::collections::HashSet::new();
            loop {
                let query = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("list-type", "2")
                    .append_pair("prefix", &prefix)
                    .finish();
                let query = if let Some(t) = next.take() {
                    if !tokens.insert(t.clone()) {
                        return Err(LlmError::transient("repeated continuation token"));
                    }
                    format!(
                        "{query}&continuation-token={}",
                        percent_encode_path_segment(&t)
                    )
                } else {
                    query
                };
                let (_, xml) = store
                    .send(
                        ctx,
                        Method::GET,
                        &format!("{base_url}?{query}"),
                        Vec::new(),
                        None,
                    )
                    .await?;
                let (names, token) = parse_page(&xml)?;
                next = token;
                for name in names {
                    if is_output_shard(&prefix, &name) && !keys.insert(name) {
                        return Err(LlmError::transient("duplicate output shard"));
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
                .map(|key| format!("s3://{bucket}/{key}"))
                .collect())
        })
    }

    fn read_object<'a>(
        &'a self,
        ctx: &'a CallContext,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<bytes::Bytes, LlmError>>, LlmError>> {
        Box::pin(async move {
            let (bucket, key) = parse_s3_uri(uri)?;
            let (url, policy) = self.object_url_and_policy(bucket, key)?;
            let signer = self.signer(policy);
            ObjectStore {
                transport: &self.transport,
                signer: &signer,
                endpoint: "aws-s3",
                content_sha256: true,
            }
            .stream(ctx, &url)
            .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s3_list_keys_from_list_objects_v2_xml() {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>bucket</Name>
  <Prefix>jobs/</Prefix>
  <KeyCount>2</KeyCount>
  <IsTruncated>false</IsTruncated>
  <Contents>
    <Key>jobs/manifest.json.out</Key>
    <LastModified>2026-12-05T12:00:00.000Z</LastModified>
    <Size>12</Size>
  </Contents>
  <Contents>
    <Key>jobs/a&amp;b.jsonl.out</Key>
    <Size>34</Size>
  </Contents>
  <CommonPrefixes><Prefix>jobs/sub/</Prefix></CommonPrefixes>
</ListBucketResult>"#;
        assert_eq!(
            parse_s3_list_keys(xml).unwrap(),
            vec!["jobs/manifest.json.out", "jobs/a&b.jsonl.out"]
        );
        assert!(
            parse_s3_list_keys(b"<ListBucketResult><KeyCount>0</KeyCount></ListBucketResult>")
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            parse_s3_list_keys(b"<ListBucketResult><Contents>"),
            Err(LlmError::Transient { .. })
        ));
    }
}
