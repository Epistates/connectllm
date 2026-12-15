//! EC2 instance metadata (IMDSv2) and ECS/EKS container credentials.

use super::{AwsCredentials, DefaultAwsCredentials};
use crate::auth::NoAuthSigner;
use crate::cloud_auth::metadata_transport;
use crate::time::parse_rfc3339_epoch_secs;
use crate::transport::{HttpTransport, percent_encode_path_segment};
use connectllm_core::{CallContext, ErrorProvenance, LlmError, SecretString, TrustedHostPolicy};
use http::Method;
use serde::Deserialize;

pub(crate) fn parse_imds_credentials_with_expiry(
    bytes: &[u8],
) -> Result<(AwsCredentials, Option<u64>), LlmError> {
    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct ImdsCreds {
        access_key_id: String,
        secret_access_key: String,
        #[serde(default)]
        token: Option<String>,
        #[serde(default)]
        expiration: Option<String>,
    }
    let parsed: ImdsCreds = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::auth_expired(format!("invalid AWS IMDSv2 credentials JSON: {err}"))
    })?;
    if parsed.access_key_id.trim().is_empty() || parsed.secret_access_key.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "AWS IMDSv2 credentials JSON missing AccessKeyId or SecretAccessKey",
        ));
    }
    let exp = parsed
        .expiration
        .as_deref()
        .and_then(parse_rfc3339_epoch_secs);
    Ok((
        AwsCredentials {
            access_key_id: parsed.access_key_id,
            secret_access_key: SecretString::from(parsed.secret_access_key),
            session_token: parsed
                .token
                .filter(|t| !t.trim().is_empty())
                .map(SecretString::from),
        },
        exp,
    ))
}

pub(crate) fn parse_container_credentials_json(
    bytes: &[u8],
) -> Result<(AwsCredentials, Option<u64>), LlmError> {
    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct ContainerCreds {
        access_key_id: String,
        secret_access_key: String,
        #[serde(default)]
        token: Option<String>,
        #[serde(default)]
        expiration: Option<String>,
    }
    let parsed: ContainerCreds = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::auth_expired(format!("invalid AWS container credentials JSON: {err}"))
    })?;
    if parsed.access_key_id.trim().is_empty() || parsed.secret_access_key.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "AWS container credentials JSON missing AccessKeyId or SecretAccessKey",
        ));
    }
    let exp = parsed
        .expiration
        .as_deref()
        .and_then(parse_rfc3339_epoch_secs);
    Ok((
        AwsCredentials {
            access_key_id: parsed.access_key_id,
            secret_access_key: SecretString::from(parsed.secret_access_key),
            session_token: parsed
                .token
                .filter(|t| !t.trim().is_empty())
                .map(SecretString::from),
        },
        exp,
    ))
}

/// The ECS and EKS Pod Identity container credential hosts, reached over plain HTTP: the
/// ECS address, the EKS Pod Identity Agent's IPv4 address and its IPv6 address.
const CONTAINER_HOSTS: [&str; 3] = ["169.254.170.2", "169.254.170.23", "[fd00:ec2::23]"];

impl DefaultAwsCredentials {
    pub(super) async fn fetch_container_credentials(
        &self,
    ) -> Result<Option<(AwsCredentials, Option<u64>)>, LlmError> {
        fetch_container_credentials_with(&|name| std::env::var(name).ok()).await
    }

    pub(super) async fn fetch_imds_credentials(
        &self,
    ) -> Result<(AwsCredentials, Option<u64>), LlmError> {
        let transport = metadata_transport()?;
        let parsed_uri: http::Uri =
            self.imds_base_url
                .parse()
                .map_err(|err| LlmError::InvalidRequest {
                    message: format!("invalid AWS IMDS URL `{}`: {err}", self.imds_base_url),
                    provenance: Box::new(ErrorProvenance::for_endpoint("aws-imds")),
                })?;
        let host = parsed_uri.host().unwrap_or_default().to_ascii_lowercase();
        let policy = if host == "169.254.169.254" {
            TrustedHostPolicy::aws_imds_only()
        } else {
            TrustedHostPolicy::localhost_only()
        };
        let signer = NoAuthSigner::with_policy(policy);
        let ctx = CallContext::pinned("aws-imds", "imds");

        let token_url = HttpTransport::join_endpoint_url(&self.imds_base_url, "/latest/api/token")?;
        let (_, _, tok_bytes) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-imds",
                None,
                &token_url,
                Method::PUT,
                &[(
                    "x-aws-ec2-metadata-token-ttl-seconds".to_string(),
                    "21600".to_string(),
                )],
                None,
            )
            .await?;
        let imds_token = String::from_utf8_lossy(&tok_bytes).trim().to_string();
        let imds_headers = vec![("x-aws-ec2-metadata-token".to_string(), imds_token)];

        let roles_url = HttpTransport::join_endpoint_url(
            &self.imds_base_url,
            "/latest/meta-data/iam/security-credentials/",
        )?;
        let (_, _, roles_bytes) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-imds",
                None,
                &roles_url,
                Method::GET,
                &imds_headers,
                None,
            )
            .await?;
        let role = String::from_utf8_lossy(&roles_bytes)
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .ok_or_else(|| LlmError::AuthExpired {
                message: "AWS IMDSv2 returned no IAM role".into(),
                provenance: Box::new(ErrorProvenance::for_endpoint("aws-imds")),
            })?
            .to_string();

        let creds_path = format!(
            "/latest/meta-data/iam/security-credentials/{}",
            percent_encode_path_segment(&role)
        );
        let creds_url = HttpTransport::join_endpoint_url(&self.imds_base_url, &creds_path)?;
        let (_, _, creds_bytes) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-imds",
                None,
                &creds_url,
                Method::GET,
                &imds_headers,
                None,
            )
            .await?;
        parse_imds_credentials_with_expiry(&creds_bytes)
    }
}

/// Container credentials from the `AWS_CONTAINER_*` variables `env` returns, or `None` when no
/// container credential URI is set.
///
/// The authorization token is read from `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` when set, on
/// every fetch because EKS Pod Identity rotates it, and only otherwise from
/// `AWS_CONTAINER_AUTHORIZATION_TOKEN`, as the AWS SDKs do.
pub(crate) async fn fetch_container_credentials_with(
    env: &(dyn Fn(&str) -> Option<String> + Sync),
) -> Result<Option<(AwsCredentials, Option<u64>)>, LlmError> {
    let url = if let Some(rel) = env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
        let trimmed = rel.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let path = if trimmed.starts_with('/') {
            trimmed.to_string()
        } else {
            format!("/{trimmed}")
        };
        format!("http://169.254.170.2{path}")
    } else if let Some(full) = env("AWS_CONTAINER_CREDENTIALS_FULL_URI") {
        let trimmed = full.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        trimmed.to_string()
    } else {
        return Ok(None);
    };

    let uri: http::Uri = url.parse().map_err(|err| {
        LlmError::invalid_request(format!(
            "invalid AWS container credentials URL `{url}`: {err}"
        ))
    })?;
    let host = uri.host().unwrap_or_default().to_ascii_lowercase();
    let policy = if CONTAINER_HOSTS.contains(&host.as_str()) {
        TrustedHostPolicy::aws_container_creds_only()
    } else if matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1" | "[::1]") {
        TrustedHostPolicy::localhost_only()
    } else {
        let host_port = match uri.port_u16() {
            Some(p) => format!("{host}:{p}"),
            None => host,
        };
        TrustedHostPolicy::https_hosts([host_port])
    };

    let mut headers = Vec::new();
    let token_file = env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE").filter(|f| !f.trim().is_empty());
    let token = if let Some(tok_file) = token_file {
        let tok = tokio::fs::read_to_string(&tok_file).await.map_err(|err| {
            LlmError::auth_expired(format!(
                "failed reading AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE `{tok_file}`: {err}"
            ))
        })?;
        Some(tok)
    } else {
        env("AWS_CONTAINER_AUTHORIZATION_TOKEN")
    };
    if let Some(tok) = token
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
    {
        if tok.contains(['\r', '\n']) {
            return Err(LlmError::auth_expired(
                "AWS container authorization token contains a line break",
            ));
        }
        headers.push(("Authorization".to_string(), tok));
    }

    let transport = metadata_transport()?;
    let signer = NoAuthSigner::with_policy(policy);
    let ctx = CallContext::pinned("aws-container", "ecs");
    let (_, _, bytes) = crate::accounting::detached(transport.send_json(
        &ctx,
        &signer,
        "aws-container",
        None,
        &url,
        Method::GET,
        &headers,
        None,
    ))
    .await?;
    Ok(Some(parse_container_credentials_json(&bytes)?))
}
