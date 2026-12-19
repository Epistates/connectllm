//! Cloud credentials: AWS, GCP and Azure token sources and signers, and the S3 and GCS
//! blob stagers for batch jobs.
//!
//! What is built depends on cargo features:
//!
//! - `aws-auth`: `AwsSigV4Signer`, the `AwsCredentialsProvider` trait and its implementations
//!   (`DefaultAwsCredentials` for the full AWS credential chain, `EnvAwsCredentials`,
//!   `StaticAwsCredentials`), and `resolve_aws_region`.
//! - `gcp-auth`: `GcpAdcTokenSource`, Application Default Credentials: user, service-account,
//!   workload and workforce identity federation, and impersonated credentials.
//! - `azure-auth`: `AzureEntraTokenSource`, Entra ID client secret, workload identity and
//!   managed identity.
//! - `batch` with `aws-auth` or `gcp-auth`: `S3BlobStager` or `GcsBlobStager`.
//!
//! Every credential request is pinned to the provider's own hosts: STS, SSO and OIDC to
//! `{service}.{region}.amazonaws.com`; Google OAuth to `oauth2.googleapis.com` and STS, IAM
//! Credentials and workforce refresh to `*.googleapis.com` (or the file's universe domain);
//! Entra to `login.microsoftonline.com` or the configured sovereign authority. The EC2 IMDS
//! and GCE metadata sources are opt-in and limited to their link-local or internal host (or
//! loopback, for tests); container credentials and Azure managed identity go to the host
//! their environment names, over plain HTTP only for loopback or the link-local addresses.
//! Metadata requests are made without any HTTP proxy, so the credentials they return never
//! pass through one. Credential requests run outside any chat attempt's accounting. Secrets
//! are held in `SecretString` and redacted from `Debug` output.

#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
use crate::auth::AccessToken;
#[cfg(any(feature = "aws-auth", feature = "gcp-auth", feature = "azure-auth"))]
use crate::transport::HttpTransport;
#[cfg(any(feature = "aws-auth", feature = "gcp-auth", feature = "azure-auth"))]
use crate::transport::TransportConfig;
#[cfg(any(feature = "aws-auth", feature = "gcp-auth", feature = "azure-auth"))]
use connectllm_core::LlmError;
#[cfg(all(test, feature = "gcp-auth"))]
use connectllm_core::SecretString;
#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
use connectllm_core::TrustedHostPolicy;
#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
use serde::Deserialize;

#[cfg(any(feature = "aws-auth", feature = "gcp-auth"))]
pub(crate) mod aws;
#[cfg(feature = "azure-auth")]
mod azure;
#[cfg(feature = "gcp-auth")]
pub(crate) mod gcp;
#[cfg(feature = "azure-auth")]
mod pinned_tls;
#[cfg(all(feature = "batch", any(feature = "aws-auth", feature = "gcp-auth")))]
mod stagers;

#[cfg(feature = "aws-auth")]
pub use aws::{
    AwsCredentials, AwsCredentialsProvider, AwsSigV4Signer, DefaultAwsCredentials,
    EnvAwsCredentials, StaticAwsCredentials, resolve_aws_region,
};
#[cfg(feature = "azure-auth")]
pub use azure::AzureEntraTokenSource;
#[cfg(feature = "gcp-auth")]
pub use gcp::GcpAdcTokenSource;
#[cfg(all(feature = "batch", feature = "gcp-auth"))]
pub use stagers::GcsBlobStager;
#[cfg(all(feature = "batch", feature = "aws-auth"))]
pub use stagers::S3BlobStager;

#[cfg(any(feature = "aws-auth", feature = "gcp-auth"))]
const REDACTED: &str = "[REDACTED]";

#[cfg(feature = "aws-auth")]
fn redacted_opt(value: &Option<String>) -> Option<&'static str> {
    value.as_ref().map(|_| REDACTED)
}

#[cfg(all(test, feature = "gcp-auth"))]
pub(crate) fn parse_oauth_token_response(bytes: &[u8]) -> Result<SecretString, LlmError> {
    parse_oauth_access_token(bytes).map(|t| t.token)
}

/// Seconds since the Unix epoch.
#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
pub(crate) fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// An OAuth 2.0 token response: `access_token`, with its lifetime from `expires_in` or, as
/// Azure managed identity endpoints send it, the Unix time `expires_on`. Either may be a
/// number or a string of digits.
#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
pub(crate) fn parse_oauth_access_token(bytes: &[u8]) -> Result<AccessToken, LlmError> {
    #[derive(Deserialize)]
    struct TokenResp {
        access_token: String,
        #[serde(default)]
        expires_in: Option<serde_json::Value>,
        #[serde(default)]
        expires_on: Option<serde_json::Value>,
    }
    fn seconds(value: Option<&serde_json::Value>) -> Option<u64> {
        match value? {
            serde_json::Value::Number(n) => n.as_u64(),
            serde_json::Value::String(s) => s.trim().parse().ok(),
            _ => None,
        }
    }
    let parsed: TokenResp = serde_json::from_slice(bytes)
        .map_err(|_| LlmError::auth_expired("invalid OAuth2 token response"))?;
    if parsed.access_token.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "OAuth2 token response contained empty access_token",
        ));
    }
    let lifetime = seconds(parsed.expires_in.as_ref()).or_else(|| {
        seconds(parsed.expires_on.as_ref()).map(|at| at.saturating_sub(now_epoch_secs()))
    });
    if lifetime == Some(0)
        || (lifetime.is_none() && (parsed.expires_in.is_some() || parsed.expires_on.is_some()))
    {
        return Err(LlmError::auth_expired(
            "OAuth2 token lifetime is invalid or expired",
        ));
    }
    let token = AccessToken::new(parsed.access_token);
    Ok(match lifetime {
        Some(secs) => token.with_expires_in(std::time::Duration::from_secs(secs)),
        None => token,
    })
}

/// Sends a credential request outside any chat attempt and returns the response body.
#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn credential_request(
    transport: &HttpTransport,
    policy: TrustedHostPolicy,
    endpoint: &str,
    url: &str,
    method: http::Method,
    headers: &[(String, String)],
    body: Option<Vec<u8>>,
) -> Result<bytes::Bytes, LlmError> {
    let signer = crate::auth::NoAuthSigner::with_policy(policy);
    let ctx = connectllm_core::CallContext::pinned(endpoint, "credentials");
    let (_, _, bytes) = crate::accounting::detached(
        transport.send_json(&ctx, &signer, endpoint, None, url, method, headers, body),
    )
    .await?;
    Ok(bytes)
}

/// The content type of an OAuth 2.0 form request.
#[cfg(any(feature = "gcp-auth", feature = "azure-auth"))]
pub(crate) fn form_headers() -> Vec<(String, String)> {
    vec![(
        "content-type".to_string(),
        "application/x-www-form-urlencoded".to_string(),
    )]
}

/// Transport for cloud metadata endpoints (EC2 IMDS, ECS/EKS container credentials, GCE
/// metadata). reqwest honours `HTTP_PROXY`/`HTTPS_PROXY` by default, which would send these
/// link-local requests, and the credentials they return, through a proxy.
#[cfg(any(feature = "aws-auth", feature = "gcp-auth", feature = "azure-auth"))]
fn metadata_transport() -> Result<HttpTransport, LlmError> {
    HttpTransport::without_proxy(TransportConfig::default())
}

#[cfg(all(test, feature = "aws-auth", feature = "gcp-auth"))]
mod tests {
    use super::aws::config::AwsProfileConfig;
    use super::gcp::{AuthorizedUserAdc, ServiceAccountAdc};

    #[test]
    fn debug_output_redacts_adc_and_profile_secrets() {
        let user = AuthorizedUserAdc {
            client_id: "client-id".into(),
            client_secret: "client-secret-value".into(),
            refresh_token: "refresh-token-value".into(),
            token_uri: None,
        };
        let sa = ServiceAccountAdc {
            client_email: "svc@example.com".into(),
            private_key: "-----BEGIN PRIVATE KEY-----secretbits".into(),
            private_key_id: None,
            token_uri: None,
        };
        let prof = AwsProfileConfig {
            aws_access_key_id: Some("AKIDEXAMPLE".into()),
            aws_secret_access_key: Some("secret-access-key-value".into()),
            aws_session_token: Some("session-token-value".into()),
            ..Default::default()
        };
        let dbg = format!("{user:?} {sa:?} {prof:?}");
        for secret in [
            "client-secret-value",
            "refresh-token-value",
            "secretbits",
            "secret-access-key-value",
            "session-token-value",
        ] {
            assert!(!dbg.contains(secret), "{secret} leaked: {dbg}");
        }
        assert!(dbg.contains("client-id") && dbg.contains("AKIDEXAMPLE"));
    }
}

#[cfg(all(test, any(feature = "gcp-auth", feature = "azure-auth")))]
#[test]
fn oauth_lifetime_errors_do_not_expose_the_response() {
    for body in [
        r#"{"access_token":"dummy","expires_in":0}"#,
        r#"{"access_token":"dummy","expires_on":"1"}"#,
        r#"{"access_token":"dummy","expires_in":"invalid"}"#,
        r#"{"access_token":{"dummy":true}}"#,
    ] {
        let error = parse_oauth_access_token(body.as_bytes()).unwrap_err();
        assert!(!error.to_string().contains("dummy"));
    }
    assert!(parse_oauth_access_token(br#"{"access_token":"dummy"}"#).is_ok());
}
