//! AWS Signature Version 4 request signing.

#[cfg(feature = "aws-auth")]
use super::{AwsCredentials, AwsCredentialsProvider};
use crate::crypto::{hex_encode, hmac_sha256, sha256_hex};
#[cfg(feature = "aws-auth")]
use crate::time::format_amz_utc;
use crate::transport::URI_ENCODE_SET;
use connectllm_core::SecretString;
#[cfg(feature = "aws-auth")]
use connectllm_core::{AuthSigner, BoxFuture, LlmError, TrustedHostPolicy};
#[cfg(feature = "aws-auth")]
use http::header::{AUTHORIZATION, HOST, HeaderName, HeaderValue};
use percent_encoding::{AsciiSet, percent_decode_str, utf8_percent_encode};
use std::collections::BTreeMap;
#[cfg(feature = "aws-auth")]
use std::sync::Arc;
#[cfg(feature = "aws-auth")]
use std::time::{SystemTime, UNIX_EPOCH};

/// Pure-Rust AWS Signature Version 4 (`AWS4-HMAC-SHA256`) signer with STS session-token support.
///
/// Signing adds `x-amz-date`, `x-amz-content-sha256` (the SHA-256 of the whole body), a `Host`
/// header when missing, `x-amz-security-token` for temporary credentials, and `Authorization`.
/// Every header present at signing time is signed. Credentials come from an
/// [`AwsCredentialsProvider`] on each request; a retry after an authentication failure asks it
/// to refresh. Paths are canonicalized the S3 way when the service is `s3` and the standard way
/// otherwise.
#[cfg(feature = "aws-auth")]
pub struct AwsSigV4Signer {
    region: String,
    service: String,
    creds_provider: Arc<dyn AwsCredentialsProvider>,
    policy: TrustedHostPolicy,
    /// Take the payload hash from the request's `x-amz-content-sha256` header (or sign
    /// `UNSIGNED-PAYLOAD` without one) instead of hashing the body, so the transport never
    /// copies the body for signing. The S3 stager sets it for uploads.
    payload_hash_from_header: bool,
}

#[cfg(feature = "aws-auth")]
impl AwsSigV4Signer {
    /// A signer for the `bedrock` service in `region`, allowing HTTPS to exactly the Bedrock
    /// runtime, control-plane and agent-runtime hosts for that region.
    #[cfg(feature = "bedrock")]
    pub fn bedrock(
        region: impl Into<String>,
        creds_provider: Arc<dyn AwsCredentialsProvider>,
    ) -> Self {
        let region = region.into();
        let policy = TrustedHostPolicy::https_hosts(
            crate::protocols::BedrockConverseAdapter::default_hosts(&region),
        );
        Self {
            region,
            service: "bedrock".to_string(),
            creds_provider,
            policy,
            payload_hash_from_header: false,
        }
    }

    /// A signer for the `bedrock` service in `region` that allows HTTPS only to
    /// `allowed_hosts` (`host` or `host:port`), for VPC endpoints, FIPS hosts or other
    /// non-default Bedrock hosts.
    pub fn bedrock_with_hosts<I, S>(
        region: impl Into<String>,
        creds_provider: Arc<dyn AwsCredentialsProvider>,
        allowed_hosts: I,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            region: region.into(),
            service: "bedrock".to_string(),
            creds_provider,
            policy: TrustedHostPolicy::https_hosts(allowed_hosts),
            payload_hash_from_header: false,
        }
    }

    /// A signer for any AWS `service` (the SigV4 signing name, such as `s3` or `bedrock`) in
    /// `region`, allowing only the hosts `policy` permits.
    pub fn new(
        region: impl Into<String>,
        service: impl Into<String>,
        creds_provider: Arc<dyn AwsCredentialsProvider>,
        policy: TrustedHostPolicy,
    ) -> Self {
        Self {
            region: region.into(),
            service: service.into(),
            creds_provider,
            policy,
            payload_hash_from_header: false,
        }
    }

    /// Signs the payload hash the caller puts in the request's `x-amz-content-sha256` header
    /// (`UNSIGNED-PAYLOAD` when it is absent) instead of hashing the body. The signer then
    /// never reads the body, so the transport sends it without a copy.
    #[cfg(feature = "batch")]
    pub(crate) fn with_payload_hash_from_header(mut self) -> Self {
        self.payload_hash_from_header = true;
        self
    }

    /// Deterministic SigV4 signing at an explicit `YYYYMMDDTHHMMSSZ` timestamp.
    pub(crate) fn sign_request_at(
        &self,
        req: &mut http::Request<Vec<u8>>,
        creds: &AwsCredentials,
        amz_date: &str,
    ) -> Result<(), LlmError> {
        if amz_date.len() != 16 || !amz_date.ends_with('Z') {
            return Err(LlmError::invalid_request(format!(
                "invalid AWS SigV4 timestamp `{amz_date}`"
            )));
        }
        let uri_str = req.uri().to_string();
        let parsed = url::Url::parse(&uri_str).map_err(|err| {
            LlmError::invalid_request(format!("invalid URI for SigV4 `{uri_str}`: {err}"))
        })?;

        let host_header_val = match parsed.port() {
            Some(p) => format!("{}:{p}", parsed.host_str().unwrap_or("")),
            None => parsed.host_str().unwrap_or("").to_string(),
        };

        let payload_hash = if self.payload_hash_from_header {
            req.headers()
                .get("x-amz-content-sha256")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("UNSIGNED-PAYLOAD")
                .to_string()
        } else {
            sha256_hex(req.body())
        };
        if !req.headers().contains_key(HOST) {
            let hv = HeaderValue::from_str(&host_header_val)
                .map_err(|err| LlmError::invalid_request(format!("invalid Host header: {err}")))?;
            req.headers_mut().insert(HOST, hv);
        }

        let amz_date_name = HeaderName::from_static("x-amz-date");
        let amz_date_val = HeaderValue::from_str(amz_date)
            .map_err(|err| LlmError::invalid_request(format!("invalid x-amz-date: {err}")))?;
        req.headers_mut().insert(amz_date_name, amz_date_val);

        let payload_name = HeaderName::from_static("x-amz-content-sha256");
        let payload_val = HeaderValue::from_str(&payload_hash).map_err(|err| {
            LlmError::invalid_request(format!("invalid payload hash header: {err}"))
        })?;
        req.headers_mut().insert(payload_name, payload_val);

        if let Some(token) = &creds.session_token {
            let tok_name = HeaderName::from_static("x-amz-security-token");
            let tok_val = HeaderValue::from_str(token.expose_secret()).map_err(|err| {
                LlmError::invalid_request(format!("invalid STS security token header: {err}"))
            })?;
            req.headers_mut().insert(tok_name, tok_val);
        }

        let headers = req
            .headers()
            .iter()
            .map(|(name, value)| (name.as_str(), value.to_str().unwrap_or("")));
        let (canonical_request, signed_headers) = self.canonical_request(
            req.method().as_str(),
            parsed.path(),
            parsed.query().unwrap_or(""),
            headers,
            &payload_hash,
        );
        let authorization =
            self.sign_canonical_request(&canonical_request, &signed_headers, creds, amz_date);
        let auth_val = HeaderValue::from_str(&authorization).map_err(|err| {
            LlmError::invalid_request(format!("invalid SigV4 authorization header: {err}"))
        })?;
        req.headers_mut().insert(AUTHORIZATION, auth_val);
        Ok(())
    }

    /// The signing scope of this signer's region and service.
    fn scope(&self) -> SigV4Scope<'_> {
        SigV4Scope {
            region: &self.region,
            service: &self.service,
        }
    }

    /// Builds the SigV4 canonical request and its `SignedHeaders` list (see
    /// [`SigV4Scope::canonical_request`]).
    fn canonical_request<'h>(
        &self,
        method: &str,
        path: &str,
        query: &str,
        headers: impl IntoIterator<Item = (&'h str, &'h str)>,
        payload_hash: &str,
    ) -> (String, String) {
        self.scope()
            .canonical_request(method, path, query, headers, payload_hash)
    }

    /// Builds the SigV4 string to sign for a canonical request at `amz_date`.
    #[cfg(test)]
    fn string_to_sign(&self, canonical_request: &str, amz_date: &str) -> String {
        self.scope().string_to_sign(canonical_request, amz_date)
    }

    /// Signs a canonical request at `amz_date` and returns the `Authorization` header value.
    fn sign_canonical_request(
        &self,
        canonical_request: &str,
        signed_headers: &str,
        creds: &AwsCredentials,
        amz_date: &str,
    ) -> String {
        self.scope().authorization(
            canonical_request,
            signed_headers,
            &creds.access_key_id,
            &creds.secret_access_key,
            amz_date,
        )
    }
}

#[cfg(feature = "aws-auth")]
impl AuthSigner for AwsSigV4Signer {
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }

    fn signs_body(&self) -> bool {
        !self.payload_hash_from_header
    }

    fn sign_request<'a>(
        &'a self,
        req: &'a mut http::Request<Vec<u8>>,
        refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let creds = self.creds_provider.credentials(refresh).await?;
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let amz_date = format_amz_utc(now_secs);
            self.sign_request_at(req, &creds, &amz_date)
        })
    }
}

/// The region and service a SigV4 signature is scoped to, and the signing steps: canonical
/// request, string to sign and `Authorization` value. [`AwsSigV4Signer`] signs with it, and so
/// does the GCP AWS-sourced workload identity federation, which signs a request without
/// sending it.
pub(crate) struct SigV4Scope<'a> {
    pub(crate) region: &'a str,
    pub(crate) service: &'a str,
}

impl SigV4Scope<'_> {
    /// Builds the SigV4 canonical request and its `SignedHeaders` list.
    ///
    /// `path` and `query` are the request's path and query as they appear in the URI. Header
    /// names may be in any case; `authorization` is skipped.
    pub(crate) fn canonical_request<'h>(
        &self,
        method: &str,
        path: &str,
        query: &str,
        headers: impl IntoIterator<Item = (&'h str, &'h str)>,
        payload_hash: &str,
    ) -> (String, String) {
        // Canonical headers (lowercased, trimmed, sorted ascending)
        let mut header_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (name, value) in headers {
            let lname = name.to_ascii_lowercase();
            if lname == "authorization" {
                continue;
            }
            header_map
                .entry(lname)
                .or_default()
                .push(collapse_ws(value));
        }

        let mut canonical_headers = String::new();
        let mut signed_headers_list = Vec::with_capacity(header_map.len());
        for (k, vals) in &header_map {
            signed_headers_list.push(k.as_str());
            canonical_headers.push_str(k);
            canonical_headers.push(':');
            canonical_headers.push_str(&vals.join(","));
            canonical_headers.push('\n');
        }
        let signed_headers = signed_headers_list.join(";");

        let canonical_uri = if self.service == "s3" {
            canonicalize_s3_uri_path(path)
        } else {
            canonicalize_uri_path(path)
        };
        let canonical_query = canonicalize_query(query);

        let canonical_request = format!(
            "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
        );
        (canonical_request, signed_headers)
    }

    /// The SigV4 credential scope, `YYYYMMDD/region/service/aws4_request`.
    fn credential_scope(&self, amz_date: &str) -> String {
        format!(
            "{}/{}/{}/aws4_request",
            &amz_date[..8],
            self.region,
            self.service
        )
    }

    /// Builds the SigV4 string to sign for a canonical request at `amz_date`
    /// (`YYYYMMDDTHHMMSSZ`, already validated).
    pub(crate) fn string_to_sign(&self, canonical_request: &str, amz_date: &str) -> String {
        format!(
            "AWS4-HMAC-SHA256\n{amz_date}\n{}\n{}",
            self.credential_scope(amz_date),
            sha256_hex(canonical_request.as_bytes())
        )
    }

    /// Derives the signing key, signs a canonical request at `amz_date` and returns the
    /// `Authorization` header value.
    pub(crate) fn authorization(
        &self,
        canonical_request: &str,
        signed_headers: &str,
        access_key_id: &str,
        secret_access_key: &SecretString,
        amz_date: &str,
    ) -> String {
        let date_stamp = &amz_date[..8];
        let string_to_sign = self.string_to_sign(canonical_request, amz_date);

        let mut k_secret = zeroize::Zeroizing::new(Vec::with_capacity(
            4 + secret_access_key.expose_secret().len(),
        ));
        k_secret.extend_from_slice(b"AWS4");
        k_secret.extend_from_slice(secret_access_key.expose_secret().as_bytes());

        let k_date = hmac_sha256(&k_secret, date_stamp.as_bytes());
        let k_region = hmac_sha256(&k_date, self.region.as_bytes());
        let k_service = hmac_sha256(&k_region, self.service.as_bytes());
        let k_signing = hmac_sha256(&k_service, b"aws4_request");
        let signature = hex_encode(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

        format!(
            "AWS4-HMAC-SHA256 Credential={access_key_id}/{}, SignedHeaders={signed_headers}, Signature={signature}",
            self.credential_scope(amz_date)
        )
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// [`URI_ENCODE_SET`] minus `/`, for encoding a whole path while keeping its separators.
const AWS_URI_PATH_ENCODE_SET: &AsciiSet = &URI_ENCODE_SET.remove(b'/');

fn aws_uri_encode(input: &str, encode_slash: bool) -> String {
    let set = if encode_slash {
        URI_ENCODE_SET
    } else {
        AWS_URI_PATH_ENCODE_SET
    };
    utf8_percent_encode(input, set).to_string()
}

/// Canonical URI for every service except S3: the path is normalized (RFC 3986 dot segments
/// resolved, empty segments from repeated slashes dropped, a trailing slash kept) and then
/// URI-encoded. The path arrives percent-encoded from the request URI, so this second encoding
/// is SigV4's double encoding.
fn canonicalize_uri_path(path: &str) -> String {
    let mut segments: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            _ => segments.push(segment),
        }
    }
    if segments.is_empty() {
        return "/".to_string();
    }
    let mut normalized = String::with_capacity(path.len() + 1);
    for segment in &segments {
        normalized.push('/');
        normalized.push_str(segment);
    }
    if path.ends_with('/') {
        normalized.push('/');
    }
    aws_uri_encode(&normalized, false)
}

fn canonicalize_s3_uri_path(path: &str) -> String {
    if path.is_empty() || path == "/" {
        return "/".to_string();
    }
    let decoded = percent_decode_str(path).decode_utf8_lossy();
    aws_uri_encode(&decoded, false)
}

fn canonicalize_query(query: &str) -> String {
    if query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<(String, String)> = query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|part| {
            let (k, v) = part.split_once('=').unwrap_or((part, ""));
            let dec_k = url::form_urlencoded::parse(k.as_bytes())
                .next()
                .map(|(dk, _)| dk.into_owned())
                .unwrap_or_else(|| k.to_string());
            let dec_v = url::form_urlencoded::parse(v.as_bytes())
                .next()
                .map(|(dv, _)| dv.into_owned())
                .unwrap_or_else(|| v.to_string());
            (aws_uri_encode(&dec_k, true), aws_uri_encode(&dec_v, true))
        })
        .collect();
    pairs.sort();
    pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&")
}

#[cfg(all(test, feature = "aws-auth"))]
mod tests {
    use super::*;
    use crate::cloud_auth::StaticAwsCredentials;
    use crate::transport::percent_encode_path_segment;
    use connectllm_core::SecretString;

    #[test]
    fn aws_uri_encode_escapes_everything_outside_the_unreserved_set() {
        for b in 0u8..=0x7f {
            let input = (b as char).to_string();
            let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
            let expected = if unreserved {
                input.clone()
            } else {
                format!("%{b:02X}")
            };
            assert_eq!(aws_uri_encode(&input, true), expected, "byte {b:#04x}");
            let path_expected = if b == b'/' { "/".to_string() } else { expected };
            assert_eq!(
                aws_uri_encode(&input, false),
                path_expected,
                "byte {b:#04x}"
            );
        }
        assert_eq!(aws_uri_encode("\u{1234}", true), "%E1%88%B4");
        assert_eq!(
            percent_encode_path_segment("arn:aws:bedrock:us-east-1:1:inference-profile/x y"),
            "arn%3Aaws%3Abedrock%3Aus-east-1%3A1%3Ainference-profile%2Fx%20y"
        );
    }

    #[test]
    fn sigv4_canonical_uri_double_encodes_non_s3_and_single_encodes_s3() {
        assert_eq!(canonicalize_uri_path(""), "/");
        assert_eq!(
            canonicalize_uri_path("/model/a%3Ab/converse"),
            "/model/a%253Ab/converse"
        );
        assert_eq!(canonicalize_s3_uri_path("/b/a%3Ab%20c"), "/b/a%3Ab%20c");
        // Malformed escapes pass through literally and are then encoded.
        assert_eq!(canonicalize_s3_uri_path("/b/100%/x%4"), "/b/100%25/x%254");
        // Invalid UTF-8 after decoding is replaced, as before.
        assert_eq!(canonicalize_s3_uri_path("/b/%FF"), "/b/%EF%BF%BD");
    }

    /// One case from the AWS SigV4 test suite (`aws4_testsuite` in botocore, Apache-2.0):
    /// the request, then the suite's canonical request, string to sign and `Authorization`.
    struct SigV4SuiteCase {
        name: &'static str,
        method: &'static str,
        path: &'static str,
        query: &'static str,
        headers: &'static [(&'static str, &'static str)],
        body: &'static str,
        canonical_request: &'static str,
        string_to_sign: &'static str,
        authorization: &'static str,
    }

    /// Checks each step of the signer against the suite. The suite's request paths are the raw
    /// paths an SDK signs, so they go straight to the canonicalization step. A real request's
    /// path is already percent-encoded on the wire, which is why non-S3 paths end up encoded
    /// twice (see `sigv4_canonical_uri_double_encodes_non_s3_and_single_encodes_s3`).
    fn check_sigv4_suite_cases(cases: &[SigV4SuiteCase]) {
        let signer = AwsSigV4Signer::new(
            "us-east-1",
            "service",
            Arc::new(StaticAwsCredentials(sigv4_suite_credentials())),
            TrustedHostPolicy::https_hosts(["example.amazonaws.com"]),
        );
        let creds = sigv4_suite_credentials();
        for case in cases {
            let (canonical_request, signed_headers) = signer.canonical_request(
                case.method,
                case.path,
                case.query,
                case.headers.iter().copied(),
                &sha256_hex(case.body.as_bytes()),
            );
            assert_eq!(
                canonical_request, case.canonical_request,
                "{}: canonical request",
                case.name
            );
            assert_eq!(
                signer.string_to_sign(&canonical_request, "20150830T123600Z"),
                case.string_to_sign,
                "{}: string to sign",
                case.name
            );
            assert_eq!(
                signer.sign_canonical_request(
                    &canonical_request,
                    &signed_headers,
                    &creds,
                    "20150830T123600Z"
                ),
                case.authorization,
                "{}: authorization",
                case.name
            );
        }
    }

    fn sigv4_suite_credentials() -> AwsCredentials {
        AwsCredentials {
            access_key_id: "AKIDEXAMPLE".into(),
            secret_access_key: SecretString::from("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"),
            session_token: None,
        }
    }

    #[test]
    fn sigv4_matches_aws_test_suite() {
        check_sigv4_suite_cases(&[
            SigV4SuiteCase {
                name: "get-vanilla",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            },
            SigV4SuiteCase {
                name: "get-vanilla-query",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            },
            SigV4SuiteCase {
                name: "get-vanilla-query-order-key",
                method: "GET",
                path: "/",
                query: "Param1=value2&Param1=Value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\nParam1=Value1&Param1=value2\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n704b4cef673542d84cdff252633f065e8daeba5f168b77116f8b1bcaf3d38f89",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=eedbc4e291e521cf13422ffca22be7d2eb8146eecf653089df300a15b2382bd1",
            },
            SigV4SuiteCase {
                name: "get-vanilla-query-order-key-case",
                method: "GET",
                path: "/",
                query: "Param2=value2&Param1=value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\nParam1=value1&Param2=value2\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n816cd5b414d056048ba4f7c5386d6e0533120fb1fcfa93762cf0fc39e2cf19e0",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500",
            },
            SigV4SuiteCase {
                name: "get-vanilla-query-order-value",
                method: "GET",
                path: "/",
                query: "Param1=value2&Param1=value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\nParam1=value1&Param1=value2\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nc968629d70850097a2d8781c9bf7edcb988b04cac14cca9be4acc3595f884606",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5772eed61e12b33fae39ee5e7012498b51d56abc0abb7c60486157bd471c4694",
            },
            SigV4SuiteCase {
                name: "get-vanilla-query-order-encoded",
                method: "GET",
                path: "/",
                query: "Param-3=Value3&Param=Value2&%E1%88%B4=Value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n%E1%88%B4=Value1&Param=Value2&Param-3=Value3\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n868294f5c38bd141c4972a373a76654f1418a8e4fc18b2e7903ae45e8ae0ec71",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=371d3713e185cc334048618a97f809c9ffe339c62934c032af5a0e595648fcac",
            },
            SigV4SuiteCase {
                name: "get-vanilla-query-unreserved",
                method: "GET",
                path: "/",
                query: "-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz=-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz=-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nc30d4703d9f799439be92736156d47ccfb2d879ddf56f5befa6d1d6aab979177",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=9c3e54bfcdf0b19771a7f523ee5669cdf59bc7cc0884027167c21bb143a40197",
            },
            SigV4SuiteCase {
                name: "get-vanilla-utf8-query",
                method: "GET",
                path: "/",
                query: "ሴ=bar",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n%E1%88%B4=bar\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\neb30c5bed55734080471a834cc727ae56beb50e5f39d1bff6d0d38cb192a7073",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=2cdec8eed098649ff3a119c94853b13c643bcf08f8b0a1d91e12c9027818dd04",
            },
            SigV4SuiteCase {
                name: "get-vanilla-empty-query-key",
                method: "GET",
                path: "/",
                query: "Param1=value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\nParam1=value1\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n1e24db194ed7d0eec2de28d7369675a243488e08526e8c1c73571282f7c517ab",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=a67d582fa61cc504c4bae71f336f98b97f1ea3c7a6bfe1b6e45aec72011b9aeb",
            },
            SigV4SuiteCase {
                name: "get-vanilla-with-session-token",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                    (
                        "X-Amz-Security-Token",
                        "6e86291e8372ff2a2260956d9b8aae1d763fbf315fa00fa31553b73ebf194267",
                    ),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\nx-amz-security-token:6e86291e8372ff2a2260956d9b8aae1d763fbf315fa00fa31553b73ebf194267\n\nhost;x-amz-date;x-amz-security-token\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n067b36aa60031588cea4a4cde1f21215227a047690c72247f1d70b32fbbfad2b",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date;x-amz-security-token, Signature=07ec1639c89043aa0e3e2de82b96708f198cceab042d4a97044c66dd9f74e7f8",
            },
            SigV4SuiteCase {
                name: "get-unreserved",
                method: "GET",
                path: "/-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n6a968768eefaa713e2a6b16b589a8ea192661f098f37349f4e2c0082757446f9",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=07ef7494c76fa4850883e2b006601f940f8a34d404d0cfa977f52a65bbf5f24f",
            },
            SigV4SuiteCase {
                name: "get-utf8",
                method: "GET",
                path: "/ሴ",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/%E1%88%B4\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n2a0a97d02205e45ce2e994789806b19270cfbbb0921b278ccf58f5249ac42102",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=8318018e0b0f223aa2bbf98705b62bb787dc9c0e678f255a891fd03141be5d85",
            },
            SigV4SuiteCase {
                name: "get-space",
                method: "GET",
                path: "/example space/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/example%20space/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n63ee75631ed7234ae61b5f736dfc7754cdccfedbff4b5128a915706ee9390d86",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=652487583200325589f1fba4c7e578f72c47cb61beeca81406b39ddec1366741",
            },
            SigV4SuiteCase {
                name: "get-special-character",
                method: "GET",
                path: "/example/$delete",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/example/%24delete\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n4053e45b5cef7cec5e17f736b1c12b3faf0388fd4c0bd24326386f132039ce5c",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=a853c9b21b528b19643d00910d35b83a10c366a10833ceefb45edd6c80e40f27",
            },
            SigV4SuiteCase {
                name: "get-header-key-duplicate",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("My-Header1", "value2"),
                    ("My-Header1", "value2"),
                    ("My-Header1", "value1"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nmy-header1:value2,value2,value1\nx-amz-date:20150830T123600Z\n\nhost;my-header1;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\ndc7f04a3abfde8d472b0ab1a418b741b7c67174dad1551b4117b15527fbe966c",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;my-header1;x-amz-date, Signature=c9d5ea9f3f72853aea855b47ea873832890dbdd183b4468f858259531a5138ea",
            },
            SigV4SuiteCase {
                name: "get-header-value-multiline",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("My-Header1", "value1\n  value2\n     value3"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nmy-header1:value1 value2 value3\nx-amz-date:20150830T123600Z\n\nhost;my-header1;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\ne99419459a677bc11de234014be3c4e72c1ea5b454ceb58b613061f5d7a162e8",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;my-header1;x-amz-date, Signature=cfd34249e4b1c8d6b91ef74165d41a32e5fab3306300901bb65a51a73575eefd",
            },
            SigV4SuiteCase {
                name: "get-header-value-order",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("My-Header1", "value4"),
                    ("My-Header1", "value1"),
                    ("My-Header1", "value3"),
                    ("My-Header1", "value2"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nmy-header1:value4,value1,value3,value2\nx-amz-date:20150830T123600Z\n\nhost;my-header1;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n31ce73cd3f3d9f66977ad3dd957dc47af14df92fcd8509f59b349e9137c58b86",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;my-header1;x-amz-date, Signature=08c7e5a9acfcfeb3ab6b2185e75ce8b1deb5e634ec47601a50643f830c755c01",
            },
            SigV4SuiteCase {
                name: "get-header-value-trim",
                method: "GET",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("My-Header1", " value1"),
                    ("My-Header2", " \"a   b   c\""),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nmy-header1:value1\nmy-header2:\"a b c\"\nx-amz-date:20150830T123600Z\n\nhost;my-header1;my-header2;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\na726db9b0df21c14f559d0a978e563112acb1b9e05476f0a6a1c7d68f28605c7",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;my-header1;my-header2;x-amz-date, Signature=acc3ed3afb60bb290fc8d2dd0098b9911fcaa05412b367055dee359757a9c736",
            },
            SigV4SuiteCase {
                name: "post-vanilla",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "POST\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n553f88c9e4d10fc9e109e2aeb65f030801b70c2f6468faca261d401ae622fc87",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b",
            },
            SigV4SuiteCase {
                name: "post-vanilla-query",
                method: "POST",
                path: "/",
                query: "Param1=value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "POST\n/\nParam1=value1\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n9d659678c1756bb3113e2ce898845a0a79dbbc57b740555917687f1b3340fbbd",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=28038455d6de14eafc1f9222cf5aa6f1a96197d7deb8263271d420d138af7f11",
            },
            SigV4SuiteCase {
                name: "post-vanilla-empty-query-value",
                method: "POST",
                path: "/",
                query: "Param1=value1",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "POST\n/\nParam1=value1\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n9d659678c1756bb3113e2ce898845a0a79dbbc57b740555917687f1b3340fbbd",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=28038455d6de14eafc1f9222cf5aa6f1a96197d7deb8263271d420d138af7f11",
            },
            SigV4SuiteCase {
                name: "post-header-key-case",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "POST\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n553f88c9e4d10fc9e109e2aeb65f030801b70c2f6468faca261d401ae622fc87",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b",
            },
            SigV4SuiteCase {
                name: "post-header-key-sort",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("My-Header1", "value1"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "POST\n/\n\nhost:example.amazonaws.com\nmy-header1:value1\nx-amz-date:20150830T123600Z\n\nhost;my-header1;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n9368318c2967cf6de74404b30c65a91e8f6253e0a8659d6d5319f1a812f87d65",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;my-header1;x-amz-date, Signature=c5410059b04c1ee005303aed430f6e6645f61f4dc9e1461ec8f8916fdf18852c",
            },
            SigV4SuiteCase {
                name: "post-header-value-case",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("My-Header1", "VALUE1"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "POST\n/\n\nhost:example.amazonaws.com\nmy-header1:VALUE1\nx-amz-date:20150830T123600Z\n\nhost;my-header1;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nd51ced243e649e3de6ef63afbbdcbca03131a21a7103a1583706a64618606a93",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;my-header1;x-amz-date, Signature=cdbc9802e29d2942e5e10b5bccfdd67c5f22c7c4e8ae67b53629efa58b974b7d",
            },
            SigV4SuiteCase {
                name: "post-sts-header-before",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                    (
                        "X-Amz-Security-Token",
                        "AQoDYXdzEPT//////////wEXAMPLEtc764bNrC9SAPBSM22wDOk4x4HIZ8j4FZTwdQWLWsKWHGBuFqwAeMicRXmxfpSPfIeoIYRqTflfKD8YUuwthAx7mSEI/qkPpKPi/kMcGdQrmGdeehM4IC1NtBmUpp2wUE8phUZampKsburEDy0KPkyQDYwT7WZ0wq5VSXDvp75YU9HFvlRd8Tx6q6fE8YQcHNVXAkiY9q6d+xo0rKwT38xVqr7ZD0u0iPPkUL64lIZbqBAz+scqKmlzm8FDrypNC9Yjc8fPOLn9FX9KSYvKTr4rvx3iSIlTJabIQwj2ICCR/oLxBA==",
                    ),
                ],
                body: "",
                canonical_request: "POST\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\nx-amz-security-token:AQoDYXdzEPT//////////wEXAMPLEtc764bNrC9SAPBSM22wDOk4x4HIZ8j4FZTwdQWLWsKWHGBuFqwAeMicRXmxfpSPfIeoIYRqTflfKD8YUuwthAx7mSEI/qkPpKPi/kMcGdQrmGdeehM4IC1NtBmUpp2wUE8phUZampKsburEDy0KPkyQDYwT7WZ0wq5VSXDvp75YU9HFvlRd8Tx6q6fE8YQcHNVXAkiY9q6d+xo0rKwT38xVqr7ZD0u0iPPkUL64lIZbqBAz+scqKmlzm8FDrypNC9Yjc8fPOLn9FX9KSYvKTr4rvx3iSIlTJabIQwj2ICCR/oLxBA==\n\nhost;x-amz-date;x-amz-security-token\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nc237e1b440d4c63c32ca95b5b99481081cb7b13c7e40434868e71567c1a882f6",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date;x-amz-security-token, Signature=85d96828115b5dc0cfc3bd16ad9e210dd772bbebba041836c64533a82be05ead",
            },
            SigV4SuiteCase {
                name: "post-x-www-form-urlencoded",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    ("Content-Type", "application/x-www-form-urlencoded"),
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "Param1=value1",
                canonical_request: "POST\n/\n\ncontent-type:application/x-www-form-urlencoded\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\ncontent-type;host;x-amz-date\n9095672bbd1f56dfc5b65f3e153adc8731a4a654192329106275f4c7b24d0b6e",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n42a5e5bb34198acb3e84da4f085bb7927f2bc277ca766e6d19c73c2154021281",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=ff11897932ad3f4e8b18135d722051e5ac45fc38421b1da7b9d196a0fe09473a",
            },
            SigV4SuiteCase {
                name: "post-x-www-form-urlencoded-parameters",
                method: "POST",
                path: "/",
                query: "",
                headers: &[
                    (
                        "Content-Type",
                        "application/x-www-form-urlencoded; charset=utf8",
                    ),
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "Param1=value1",
                canonical_request: "POST\n/\n\ncontent-type:application/x-www-form-urlencoded; charset=utf8\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\ncontent-type;host;x-amz-date\n9095672bbd1f56dfc5b65f3e153adc8731a4a654192329106275f4c7b24d0b6e",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n2e1cf7ed91881a30569e46552437e4156c823447bf1781b921b5d486c568dd1c",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=1a72ec8f64bd914b0e42e42607c7fbce7fb2c7465f63e3092b3b0d39fa77a6fe",
            },
        ]);
    }

    /// The suite's `normalize-path` cases: dot segments are resolved and empty segments
    /// (repeated slashes) are dropped for every service except S3.
    #[test]
    fn sigv4_normalizes_paths_like_the_aws_test_suite() {
        check_sigv4_suite_cases(&[
            SigV4SuiteCase {
                name: "get-relative",
                method: "GET",
                path: "/example/..",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            },
            SigV4SuiteCase {
                name: "get-relative-relative",
                method: "GET",
                path: "/example1/example2/../..",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            },
            SigV4SuiteCase {
                name: "get-slash",
                method: "GET",
                path: "//",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            },
            SigV4SuiteCase {
                name: "get-slash-dot-slash",
                method: "GET",
                path: "/./",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            },
            SigV4SuiteCase {
                name: "get-slash-pointless-dot",
                method: "GET",
                path: "/./example",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/example\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\n214d50c111a8edc4819da6a636336472c916b5240f51e9a51b5c3305180cf702",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=ef75d96142cf21edca26f06005da7988e4f8dc83a165a80865db7089db637ec5",
            },
            SigV4SuiteCase {
                name: "get-slashes",
                method: "GET",
                path: "//example//",
                query: "",
                headers: &[
                    ("Host", "example.amazonaws.com"),
                    ("X-Amz-Date", "20150830T123600Z"),
                ],
                body: "",
                canonical_request: "GET\n/example/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                string_to_sign: "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\ncb96b4ac96d501f7c5c15bc6d67b3035061cfced4af6585ad927f7e6c985c015",
                authorization: "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=9a624bd73a37c9a373b5312afbebe7a714a789de108f0bdfe846570885f57e84",
            },
        ]);
    }

    #[test]
    fn sigv4_signs_repeated_slashes_like_a_single_slash_except_for_s3() {
        let sign = |service: &str, uri: &str| {
            let signer = AwsSigV4Signer::new(
                "us-east-1",
                service,
                Arc::new(StaticAwsCredentials(sigv4_suite_credentials())),
                TrustedHostPolicy::https_hosts(["example.amazonaws.com"]),
            );
            let mut req = http::Request::builder()
                .method("GET")
                .uri(uri)
                .body(Vec::new())
                .unwrap();
            signer
                .sign_request_at(&mut req, &sigv4_suite_credentials(), "20150830T123600Z")
                .unwrap();
            req.headers()[AUTHORIZATION].to_str().unwrap().to_string()
        };
        assert_eq!(
            sign(
                "bedrock",
                "https://example.amazonaws.com//model//x/converse"
            ),
            sign("bedrock", "https://example.amazonaws.com/model/x/converse")
        );
        assert_ne!(
            sign("s3", "https://example.amazonaws.com/bucket//key"),
            sign("s3", "https://example.amazonaws.com/bucket/key")
        );
    }
}
