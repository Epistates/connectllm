//! S3 and GCS blob stagers for provider batch jobs.
//!
//! Both stagers upload without holding a whole file in memory: a file up to the part size goes
//! up in one request, and a larger one as a multipart upload (the S3 API, or the GCS XML API's
//! S3-compatible multipart upload), one part in memory at a time. Results are listed and then
//! read one shard at a time, so a batch adapter can yield rows before later shards are fetched.

#[cfg(feature = "gcp-auth")]
mod gcs;
#[cfg(feature = "aws-auth")]
mod s3;

#[cfg(feature = "gcp-auth")]
pub use gcs::GcsBlobStager;
#[cfg(feature = "aws-auth")]
pub use s3::S3BlobStager;

use crate::transport::HttpTransport;
use connectllm_core::{AuthSigner, BlobStager, BoxStream, CallContext, LlmError};
use http::{HeaderMap, Method};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// The default multipart part size, and the size above which an upload goes in parts.
const DEFAULT_PART_SIZE: u64 = 64 * 1024 * 1024;
/// The smallest part S3 and GCS accept (every part but the last).
const MIN_PART_SIZE: u64 = 5 * 1024 * 1024;
/// The largest part S3 and GCS accept.
const MAX_PART_SIZE: u64 = 5 * 1024 * 1024 * 1024;
/// The most parts one multipart upload may have.
const MAX_PARTS: u64 = 10_000;

/// The object key a blob stager writes `target_hint` to: the hint with characters other than
/// `[A-Za-z0-9._-]` replaced by `-`, ending in `.jsonl`, under `prefix`.
fn staged_object_key(prefix: &str, target_hint: &str) -> String {
    let clean: String = target_hint
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let file = if clean != target_hint || clean.is_empty() || clean.ends_with(".jsonl") {
        let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, target_hint.as_bytes());
        let mut hash = String::new();
        use std::fmt::Write;
        for b in digest.as_ref() {
            let _ = write!(hash, "{b:02x}");
        }
        format!("~{hash}.jsonl")
    } else {
        format!("{clean}.jsonl")
    };
    if prefix.is_empty() {
        file
    } else {
        format!("{prefix}/{file}")
    }
}

/// Whether `key` names one JSONL object rather than a directory of output shards.
fn is_jsonl_object_key(key: &str) -> bool {
    !key.ends_with('/') && (key.ends_with(".jsonl") || key.ends_with(".jsonl.out"))
}

/// The listing prefix for the output directory `key`: the key with a trailing `/`, so a
/// directory never matches a sibling whose name merely starts the same way.
fn directory_prefix(key: &str) -> String {
    if key.is_empty() || key.ends_with('/') {
        key.to_string()
    } else {
        format!("{key}/")
    }
}

/// Whether a listed object under `prefix` is an output shard: a `.jsonl` or `.jsonl.out` file
/// that is not a provider's manifest.
fn is_output_shard(prefix: &str, name: &str) -> bool {
    name.starts_with(prefix)
        && (name.ends_with(".jsonl") || name.ends_with(".jsonl.out"))
        && !name.ends_with("manifest.jsonl")
}

/// The multipart part size for a `size`-byte upload: `preferred`, raised when needed to stay
/// within the part-count limit.
fn part_size_for(size: u64, preferred: u64) -> u64 {
    preferred
        .max(size.div_ceil(MAX_PARTS))
        .clamp(MIN_PART_SIZE.min(preferred), MAX_PART_SIZE)
}

fn read_error(path: &Path, err: std::io::Error) -> LlmError {
    LlmError::transient(format!(
        "failed reading local batch JSONL `{}`: {err}",
        path.display()
    ))
}

/// Reads exactly `len` bytes of `file` into a fresh buffer.
async fn read_part(file: &mut tokio::fs::File, path: &Path, len: u64) -> Result<Vec<u8>, LlmError> {
    let len = usize::try_from(len)
        .map_err(|_| LlmError::invalid_request("upload part exceeds addressable memory"))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)
        .await
        .map_err(|err| read_error(path, err))?;
    Ok(buf)
}

/// The text of the first `<tag>` element in an XML response, with the five predefined
/// entities decoded.
fn xml_element_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = start + xml[start..].find(&close)?;
    Some(
        xml[start..end]
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&amp;", "&"),
    )
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Where uploads and downloads go: a transport, a signer whose host policy allows the store,
/// and whether each request carries the SHA-256 of its body in `x-amz-content-sha256` (S3,
/// whose signer then signs that header instead of reading and copying the body).
struct ObjectStore<'a> {
    transport: &'a HttpTransport,
    signer: &'a dyn AuthSigner,
    endpoint: &'static str,
    content_sha256: bool,
}

impl ObjectStore<'_> {
    async fn send(
        &self,
        ctx: &CallContext,
        method: Method,
        url: &str,
        mut headers: Vec<(String, String)>,
        body: Option<Vec<u8>>,
    ) -> Result<(HeaderMap, bytes::Bytes), LlmError> {
        if self.content_sha256 {
            let hash = crate::crypto::sha256_hex(body.as_deref().unwrap_or_default());
            headers.push(("x-amz-content-sha256".to_string(), hash));
        }
        let (_, resp_headers, resp) = self
            .transport
            .send_json(
                ctx,
                self.signer,
                self.endpoint,
                None,
                url,
                method,
                &headers,
                body,
            )
            .await?;
        Ok((resp_headers, resp))
    }

    async fn stream(
        &self,
        ctx: &CallContext,
        url: &str,
    ) -> Result<BoxStream<'static, Result<bytes::Bytes, LlmError>>, LlmError> {
        let mut headers = vec![("accept".to_string(), "*/*".to_string())];
        if self.content_sha256 {
            headers.push((
                "x-amz-content-sha256".to_string(),
                crate::crypto::sha256_hex(b""),
            ));
        }
        let (_, _, body) = self
            .transport
            .send_stream(
                ctx,
                self.signer,
                self.endpoint,
                None,
                url,
                Method::GET,
                &headers,
                None,
            )
            .await?;
        Ok(body)
    }

    /// Uploads the `size`-byte file at `path` to `object_url` as an S3-style multipart upload
    /// (`?uploads`, `?partNumber=&uploadId=`, `?uploadId=`), holding one part in memory at a
    /// time. A failed upload is aborted so its parts are not kept (and billed).
    async fn multipart_upload(
        &self,
        ctx: &CallContext,
        object_url: &str,
        path: &Path,
        size: u64,
        part_size: u64,
    ) -> Result<(), LlmError> {
        let (_, created) = self
            .send(
                ctx,
                Method::POST,
                &format!("{object_url}?uploads"),
                vec![("content-type".to_string(), "application/jsonl".to_string())],
                None,
            )
            .await?;
        let upload_id = xml_element_text(&String::from_utf8_lossy(&created), "UploadId")
            .filter(|id| !id.is_empty())
            .ok_or_else(|| LlmError::transient("multipart upload response has no UploadId"))?;
        let encoded_id = crate::transport::percent_encode_path_segment(&upload_id);
        let result = self
            .upload_parts(ctx, object_url, &encoded_id, path, size, part_size)
            .await;
        if result.is_err() {
            // Best effort: an unaborted upload's parts stay billed until a lifecycle rule
            // removes them.
            let _ = self
                .send(
                    ctx,
                    Method::DELETE,
                    &format!("{object_url}?uploadId={encoded_id}"),
                    Vec::new(),
                    None,
                )
                .await;
        }
        result
    }

    async fn upload_parts(
        &self,
        ctx: &CallContext,
        object_url: &str,
        encoded_id: &str,
        path: &Path,
        size: u64,
        part_size: u64,
    ) -> Result<(), LlmError> {
        let mut file = tokio::fs::File::open(path)
            .await
            .map_err(|err| read_error(path, err))?;
        let mut complete = String::from("<CompleteMultipartUpload>");
        let mut offset = 0u64;
        let mut number = 0u64;
        while offset < size {
            number += 1;
            let len = part_size.min(size - offset);
            let part = read_part(&mut file, path, len).await?;
            let (headers, _) = self
                .send(
                    ctx,
                    Method::PUT,
                    &format!("{object_url}?partNumber={number}&uploadId={encoded_id}"),
                    vec![(
                        "content-type".to_string(),
                        "application/octet-stream".to_string(),
                    )],
                    Some(part),
                )
                .await?;
            let etag = headers
                .get(http::header::ETAG)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| LlmError::transient("multipart upload part has no ETag"))?;
            complete.push_str(&format!(
                "<Part><PartNumber>{number}</PartNumber><ETag>{}</ETag></Part>",
                xml_escape(etag)
            ));
            offset += len;
        }
        complete.push_str("</CompleteMultipartUpload>");
        let (_, done) = self
            .send(
                ctx,
                Method::POST,
                &format!("{object_url}?uploadId={encoded_id}"),
                vec![("content-type".to_string(), "application/xml".to_string())],
                Some(complete.into_bytes()),
            )
            .await?;
        // S3 can report a failed completion in a 200 response.
        let done = String::from_utf8_lossy(&done);
        if done.contains("<Error>") {
            return Err(LlmError::transient(format!(
                "multipart upload completion failed: {}",
                xml_element_text(&done, "Message").unwrap_or_default()
            )));
        }
        Ok(())
    }
}

/// Reads a whole local file, for an upload no larger than one part.
async fn read_small_file(path: &Path, size: u64) -> Result<Vec<u8>, LlmError> {
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|err| read_error(path, err))?;
    read_part(&mut file, path, size).await
}

async fn local_file_size(path: &Path) -> Result<u64, LlmError> {
    tokio::fs::metadata(path)
        .await
        .map(|m| m.len())
        .map_err(|err| read_error(path, err))
}

/// `download_jsonl` for a stager that lists and reads objects: every shard of `uri`, joined in
/// order (with a newline after a shard that lacks one) and renamed into place at the end.
async fn download_listed(
    stager: &(impl BlobStager + ?Sized),
    ctx: &CallContext,
    uri: &str,
    local_dest: &Path,
) -> Result<(), LlmError> {
    let shards = stager.list_jsonl(ctx, uri).await?;
    let mut download = Download::new(local_dest).await?;
    for shard in shards {
        let body = stager.read_object(ctx, &shard).await?;
        download.append(body).await?;
    }
    download.finish(local_dest).await
}

/// Keep a partial download out of view. Close the file before cleaning up on cancellation.
struct Download {
    file: Option<tokio::fs::File>,
    path: PathBuf,
}
impl Drop for Download {
    fn drop(&mut self) {
        self.file.take();
        let _ = std::fs::remove_file(&self.path);
    }
}
fn io_error(e: std::io::Error) -> LlmError {
    LlmError::transient(format!("batch download: {e}"))
}
impl Download {
    async fn new(dest: &Path) -> Result<Self, LlmError> {
        if let Some(dir) = dest.parent() {
            tokio::fs::create_dir_all(dir).await.map_err(io_error)?;
        }
        let mut nonce = [0u8; 16];
        aws_lc_rs::rand::fill(&mut nonce)
            .map_err(|_| LlmError::transient("randomness unavailable"))?;
        let path = dest.with_extension(format!("{:x}.partial", u128::from_le_bytes(nonce)));
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = tokio::fs::File::from_std(opts.open(&path).map_err(io_error)?);
        Ok(Self {
            file: Some(file),
            path,
        })
    }
    async fn append(
        &mut self,
        mut stream: BoxStream<'static, Result<bytes::Bytes, LlmError>>,
    ) -> Result<(), LlmError> {
        use futures_util::StreamExt;
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| LlmError::transient("closed download"))?;
        let mut newline = true;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            if let Some(last) = bytes.last() {
                newline = *last == b'\n';
            }
            file.write_all(&bytes).await.map_err(io_error)?;
        }
        if !newline {
            file.write_all(b"\n").await.map_err(io_error)?;
        }
        Ok(())
    }
    async fn finish(mut self, dest: &Path) -> Result<(), LlmError> {
        if let Some(mut f) = self.file.take() {
            f.flush().await.map_err(io_error)?;
        }
        tokio::fs::rename(&self.path, dest).await.map_err(io_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_size_stays_within_the_part_limits() {
        assert_eq!(part_size_for(1, DEFAULT_PART_SIZE), DEFAULT_PART_SIZE);
        // 1 TB in 64 MiB parts would need more than 10,000 parts.
        let tb = 1_000_000_000_000u64;
        let size = part_size_for(tb, DEFAULT_PART_SIZE);
        assert!(tb.div_ceil(size) <= MAX_PARTS && size > DEFAULT_PART_SIZE);
        assert_eq!(
            part_size_for(u64::MAX / 2, DEFAULT_PART_SIZE),
            MAX_PART_SIZE
        );
    }

    #[test]
    fn xml_upload_id_and_listing_prefixes() {
        assert_eq!(
            xml_element_text(
                "<InitiateMultipartUploadResult><UploadId>a&amp;b</UploadId></InitiateMultipartUploadResult>",
                "UploadId"
            )
            .as_deref(),
            Some("a&b")
        );
        assert_eq!(xml_element_text("<X/>", "UploadId"), None);
        assert_eq!(directory_prefix("out/run1"), "out/run1/");
        assert_eq!(directory_prefix("out/"), "out/");
        assert!(is_output_shard("out/", "out/predictions.jsonl"));
        assert!(!is_output_shard("out/", "out/manifest.json.out"));
        assert!(!is_output_shard("out/", "other/a.jsonl"));
        assert!(is_jsonl_object_key("out/a.jsonl.out"));
        assert!(!is_jsonl_object_key("out/run1"));
    }
}
