//! GCP federated and impersonated credentials: `external_account` (workload and workforce
//! identity federation), `external_account_authorized_user` and
//! `impersonated_service_account`.
//!
//! Field names and request shapes follow Google's AIP-4117 and the `google-auth` libraries:
//! the subject token is exchanged at the Security Token Service with an RFC 8693 token
//! exchange, then optionally for a service account's token with IAM Credentials
//! `generateAccessToken`. AWS-sourced files sign an STS request as the subject token (see
//! [`aws`]).

mod aws;

use super::{CLOUD_PLATFORM, Env, GcpAdcTokenSource};
use crate::auth::AccessToken;
use crate::cloud_auth::{
    credential_request, form_headers, metadata_transport, now_epoch_secs, parse_oauth_access_token,
};
use crate::time::parse_rfc3339_epoch_secs;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use connectllm_core::{LlmError, SecretString, TrustedHostPolicy};
use http::Method;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::time::Duration;

const TOKEN_EXCHANGE: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const ACCESS_TOKEN_TYPE: &str = "urn:ietf:params:oauth:token-type:access_token";
const SAML2_TOKEN_TYPE: &str = "urn:ietf:params:oauth:token-type:saml2";
const DEFAULT_LIFETIME_SECS: u64 = 3600;
const EXECUTABLE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_SUBJECT_TOKEN_BYTES: u64 = 1024 * 1024;

fn invalid(what: &str, err: impl std::fmt::Display) -> LlmError {
    LlmError::auth_expired(format!("invalid GCP {what}: {err}"))
}

/// An `external_account` file. Secrets are never printed: there is no `Debug`.
#[derive(Deserialize)]
struct ExternalAccount {
    audience: String,
    subject_token_type: String,
    #[serde(default)]
    token_url: Option<String>,
    #[serde(default)]
    service_account_impersonation_url: Option<String>,
    #[serde(default)]
    service_account_impersonation: Option<ImpersonationOptions>,
    credential_source: CredentialSource,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    client_secret: Option<String>,
    #[serde(default)]
    workforce_pool_user_project: Option<String>,
    #[serde(default)]
    universe_domain: Option<String>,
}

#[derive(Deserialize)]
struct ImpersonationOptions {
    #[serde(default)]
    token_lifetime_seconds: Option<u64>,
}

#[derive(Deserialize)]
struct CredentialSource {
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    format: Option<SubjectFormat>,
    #[serde(default)]
    executable: Option<ExecutableSource>,
    #[serde(default)]
    environment_id: Option<String>,
    #[serde(default)]
    region_url: Option<String>,
    #[serde(default)]
    regional_cred_verification_url: Option<String>,
    #[serde(default)]
    imdsv2_session_token_url: Option<String>,
}

#[derive(Deserialize)]
struct SubjectFormat {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    subject_token_field_name: Option<String>,
}

#[derive(Deserialize)]
struct ExecutableSource {
    command: String,
    #[serde(default)]
    timeout_millis: Option<u64>,
    #[serde(default)]
    output_file: Option<String>,
}

/// What an executable prints, or leaves in its `output_file`.
#[derive(Deserialize)]
struct ExecutableResponse {
    version: u32,
    success: bool,
    #[serde(default)]
    token_type: Option<String>,
    #[serde(default)]
    id_token: Option<String>,
    #[serde(default)]
    saml_response: Option<String>,
    #[serde(default)]
    expiration_time: Option<u64>,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

/// `Authorization: Basic` for STS client authentication.
fn basic_auth(client_id: &str, client_secret: Option<&str>) -> (String, String) {
    let pair = format!("{client_id}:{}", client_secret.unwrap_or_default());
    (
        "authorization".to_string(),
        format!("Basic {}", STANDARD.encode(pair)),
    )
}

/// A token for an `external_account` file.
pub(super) async fn exchange(
    source: &GcpAdcTokenSource,
    adc: &serde_json::Value,
    env: Env<'_>,
) -> Result<AccessToken, LlmError> {
    let account = ExternalAccount::deserialize(adc)
        .map_err(|err| invalid("external_account credentials", err))?;
    let subject_token = subject_token(source, &account, env).await?;

    let universe = account.universe_domain.as_deref();
    let token_url = account.token_url.clone().unwrap_or_else(|| {
        format!(
            "https://sts.{}/v1/token",
            universe
                .filter(|u| !u.trim().is_empty())
                .unwrap_or("googleapis.com")
        )
    });
    let client_id = account.client_id.as_deref().filter(|id| !id.is_empty());
    let body = {
        let mut form = url::form_urlencoded::Serializer::new(String::new());
        form.append_pair("grant_type", TOKEN_EXCHANGE)
            .append_pair("requested_token_type", ACCESS_TOKEN_TYPE)
            .append_pair("audience", &account.audience)
            .append_pair("scope", CLOUD_PLATFORM)
            .append_pair("subject_token_type", &account.subject_token_type)
            .append_pair("subject_token", subject_token.expose_secret());
        // A workforce pool bills the user project only when the client does not authenticate.
        if client_id.is_none()
            && let Some(project) = account
                .workforce_pool_user_project
                .as_deref()
                .filter(|p| !p.trim().is_empty())
        {
            form.append_pair(
                "options",
                &serde_json::json!({ "userProject": project }).to_string(),
            );
        }
        form.finish()
    };
    let mut headers = form_headers();
    if let Some(id) = client_id {
        headers.push(basic_auth(id, account.client_secret.as_deref()));
    }
    let policy = source.api_policy(universe);
    let resp = credential_request(
        source.transport(),
        policy.clone(),
        "gcp-sts",
        &token_url,
        Method::POST,
        &headers,
        Some(body.into_bytes()),
    )
    .await?;
    let federated = parse_oauth_access_token(&resp)?;

    let Some(url) = account
        .service_account_impersonation_url
        .as_deref()
        .filter(|u| !u.trim().is_empty())
    else {
        return Ok(federated);
    };
    let lifetime = account
        .service_account_impersonation
        .and_then(|o| o.token_lifetime_seconds)
        .unwrap_or(DEFAULT_LIFETIME_SECS);
    generate_access_token(source, policy, url, &federated.token, &[], lifetime).await
}

/// The external subject token, from a file, a URL or an executable.
async fn subject_token(
    source: &GcpAdcTokenSource,
    account: &ExternalAccount,
    env: Env<'_>,
) -> Result<SecretString, LlmError> {
    let cs = &account.credential_source;
    if let Some(environment_id) = cs.environment_id.as_deref() {
        let aws = aws::AwsSource {
            environment_id,
            region_url: cs.region_url.as_deref(),
            url: cs.url.as_deref(),
            regional_cred_verification_url: cs.regional_cred_verification_url.as_deref(),
            imdsv2_session_token_url: cs.imdsv2_session_token_url.as_deref(),
        };
        return aws::subject_token(&aws, &account.audience, env).await;
    }
    if let Some(exe) = &cs.executable {
        return executable_token(account, exe, env).await;
    }
    let raw = if let Some(path) = cs.file.as_deref() {
        let meta = tokio::fs::metadata(path)
            .await
            .map_err(|err| invalid(&format!("subject token file `{path}`"), err))?;
        if meta.len() > MAX_SUBJECT_TOKEN_BYTES {
            return Err(invalid(
                &format!("subject token file `{path}`"),
                "too large",
            ));
        }
        tokio::fs::read(path)
            .await
            .map_err(|err| invalid(&format!("subject token file `{path}`"), err))?
    } else if let Some(url) = cs.url.as_deref() {
        let uri: http::Uri = url
            .parse()
            .map_err(|err| invalid(&format!("subject token URL `{url}`"), err))?;
        let host = uri.host().unwrap_or_default().to_ascii_lowercase();
        let (policy, transport) = match host.as_str() {
            // The link-local metadata address (Azure IMDS for Azure-hosted workloads).
            "169.254.169.254" => (TrustedHostPolicy::aws_imds_only(), metadata_transport()?),
            "metadata.google.internal" => (
                TrustedHostPolicy::gce_metadata_only(),
                metadata_transport()?,
            ),
            "localhost" | "127.0.0.1" | "::1" | "[::1]" => {
                (TrustedHostPolicy::localhost_only(), metadata_transport()?)
            }
            _ => (
                TrustedHostPolicy::for_base_url(url)?,
                source.transport().clone(),
            ),
        };
        let headers: Vec<(String, String)> = cs
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        credential_request(
            &transport,
            policy,
            "gcp-subject-token",
            url,
            Method::GET,
            &headers,
            None,
        )
        .await?
        .to_vec()
    } else {
        return Err(LlmError::auth_expired(
            "GCP external_account credential_source needs a file, url or executable",
        ));
    };
    parse_subject_token(&raw, cs.format.as_ref())
}

/// Reads the subject token as text, or from a field of a JSON document.
fn parse_subject_token(
    raw: &[u8],
    format: Option<&SubjectFormat>,
) -> Result<SecretString, LlmError> {
    let kind = format
        .and_then(|f| f.kind.as_deref())
        .unwrap_or("text")
        .to_ascii_lowercase();
    let token = match kind.as_str() {
        "text" => String::from_utf8(raw.to_vec())
            .map_err(|err| invalid("subject token", err))?
            .trim()
            .to_string(),
        "json" => {
            let field = format
                .and_then(|f| f.subject_token_field_name.as_deref())
                .ok_or_else(|| {
                    LlmError::auth_expired(
                        "GCP credential_source.format.subject_token_field_name is required for json",
                    )
                })?;
            let doc: serde_json::Value =
                serde_json::from_slice(raw).map_err(|err| invalid("subject token JSON", err))?;
            doc.get(field)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| {
                    LlmError::auth_expired(format!(
                        "GCP subject token JSON has no string field `{field}`"
                    ))
                })?
        }
        other => {
            return Err(LlmError::auth_expired(format!(
                "unsupported GCP credential_source.format.type `{other}`"
            )));
        }
    };
    if token.is_empty() {
        return Err(LlmError::auth_expired("GCP subject token is empty"));
    }
    Ok(SecretString::from(token))
}

/// Runs an executable credential source, reusing an unexpired `output_file` response.
async fn executable_token(
    account: &ExternalAccount,
    exe: &ExecutableSource,
    env: Env<'_>,
) -> Result<SecretString, LlmError> {
    if env("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES").as_deref() != Some("1") {
        return Err(LlmError::auth_expired(
            "GCP executable-sourced credentials need GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES=1",
        ));
    }
    let timeout = match exe.timeout_millis {
        None => EXECUTABLE_TIMEOUT,
        Some(ms @ 5_000..=120_000) => Duration::from_millis(ms),
        Some(ms) => {
            return Err(LlmError::auth_expired(format!(
                "GCP executable timeout_millis {ms} must be between 5000 and 120000"
            )));
        }
    };
    let output_file = exe.output_file.as_deref().filter(|f| !f.trim().is_empty());
    if let Some(path) = output_file
        && let Ok(bytes) = tokio::fs::read(path).await
        && let Ok(cached) = executable_response(account, &bytes, true)
    {
        return Ok(cached);
    }

    let mut argv = exe.command.split_whitespace();
    let program = argv
        .next()
        .ok_or_else(|| LlmError::auth_expired("GCP executable command is empty"))?;
    if !std::path::Path::new(program).is_absolute() {
        return Err(LlmError::auth_expired(
            "GCP executable command must start with an absolute path",
        ));
    }
    let mut command = tokio::process::Command::new(program);
    command
        .args(argv)
        .env("GOOGLE_EXTERNAL_ACCOUNT_AUDIENCE", &account.audience)
        .env(
            "GOOGLE_EXTERNAL_ACCOUNT_TOKEN_TYPE",
            &account.subject_token_type,
        )
        .env("GOOGLE_EXTERNAL_ACCOUNT_INTERACTIVE", "0")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    if let Some(email) = account
        .service_account_impersonation_url
        .as_deref()
        .and_then(impersonated_email)
    {
        command.env("GOOGLE_EXTERNAL_ACCOUNT_IMPERSONATED_EMAIL", email);
    }
    if let Some(path) = output_file {
        command.env("GOOGLE_EXTERNAL_ACCOUNT_OUTPUT_FILE", path);
    }
    let child = command
        .spawn()
        .map_err(|err| invalid("executable credential source", err))?;
    let output = tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .map_err(|_| LlmError::auth_expired("GCP executable credential source timed out"))?
        .map_err(|err| invalid("executable credential source", err))?;
    if !output.status.success() {
        return Err(LlmError::auth_expired(format!(
            "GCP executable credential source exited with {}",
            output.status
        )));
    }
    executable_response(account, &output.stdout, output_file.is_some())
}

/// Validates an executable's response. A response read from or meant for an output file
/// must carry `expiration_time`; an expired response is refused.
fn executable_response(
    account: &ExternalAccount,
    bytes: &[u8],
    needs_expiry: bool,
) -> Result<SecretString, LlmError> {
    let resp: ExecutableResponse =
        serde_json::from_slice(bytes).map_err(|err| invalid("executable response", err))?;
    if resp.version > 1 {
        return Err(LlmError::auth_expired(format!(
            "unsupported GCP executable response version {}",
            resp.version
        )));
    }
    if !resp.success {
        return Err(LlmError::auth_expired(format!(
            "GCP executable credential source failed: {} {}",
            resp.code.unwrap_or_default(),
            resp.message.unwrap_or_default()
        )));
    }
    match resp.expiration_time {
        Some(at) if at <= now_epoch_secs() => {
            return Err(LlmError::auth_expired(
                "GCP executable response has expired",
            ));
        }
        None if needs_expiry => {
            return Err(LlmError::auth_expired(
                "GCP executable response needs expiration_time with an output_file",
            ));
        }
        _ => {}
    }
    let token_type = resp.token_type.unwrap_or_default();
    if token_type != account.subject_token_type {
        return Err(LlmError::auth_expired(format!(
            "GCP executable returned token_type `{token_type}`, expected `{}`",
            account.subject_token_type
        )));
    }
    let token = if token_type == SAML2_TOKEN_TYPE {
        resp.saml_response
    } else {
        resp.id_token
    };
    token
        .filter(|t| !t.trim().is_empty())
        .map(SecretString::from)
        .ok_or_else(|| LlmError::auth_expired("GCP executable response has no token"))
}

/// The service account email in an impersonation URL
/// (`…/serviceAccounts/{email}:generateAccessToken`).
fn impersonated_email(url: &str) -> Option<&str> {
    let end = url.find(":generateAccessToken")?;
    let start = url[..end].rfind('/')? + 1;
    Some(&url[start..end]).filter(|e| !e.is_empty())
}

/// Exchanges `source_token` for a token of the service account named in `url`.
async fn generate_access_token(
    source: &GcpAdcTokenSource,
    policy: TrustedHostPolicy,
    url: &str,
    source_token: &SecretString,
    delegates: &[String],
    lifetime_secs: u64,
) -> Result<AccessToken, LlmError> {
    if impersonated_email(url).is_none() {
        return Err(LlmError::auth_expired(format!(
            "GCP service_account_impersonation_url `{url}` does not name a service account's generateAccessToken"
        )));
    }
    let mut body = serde_json::json!({
        "scope": [CLOUD_PLATFORM],
        "lifetime": format!("{lifetime_secs}s"),
    });
    if !delegates.is_empty() {
        body["delegates"] = serde_json::json!(delegates);
    }
    let headers = vec![
        ("content-type".to_string(), "application/json".to_string()),
        (
            "authorization".to_string(),
            format!("Bearer {}", source_token.expose_secret()),
        ),
    ];
    let resp = credential_request(
        source.transport(),
        policy,
        "gcp-iamcredentials",
        url,
        Method::POST,
        &headers,
        Some(body.to_string().into_bytes()),
    )
    .await?;
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Generated {
        access_token: String,
        expire_time: String,
    }
    let generated: Generated = serde_json::from_slice(&resp)
        .map_err(|err| invalid("generateAccessToken response", err))?;
    if generated.access_token.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "GCP generateAccessToken returned an empty accessToken",
        ));
    }
    let token = AccessToken::new(generated.access_token);
    Ok(match parse_rfc3339_epoch_secs(&generated.expire_time) {
        Some(at) => token.with_expires_in(Duration::from_secs(at.saturating_sub(now_epoch_secs()))),
        None => token,
    })
}

/// An `external_account_authorized_user` file (workforce identity federation sign-in).
#[derive(Deserialize)]
struct ExternalAuthorizedUser {
    refresh_token: String,
    token_url: String,
    client_id: String,
    client_secret: String,
    #[serde(default)]
    universe_domain: Option<String>,
}

/// Refreshes an `external_account_authorized_user` token at its `token_url`, with the client
/// authenticating by HTTP Basic.
pub(super) async fn refresh_authorized_user(
    source: &GcpAdcTokenSource,
    bytes: &[u8],
) -> Result<AccessToken, LlmError> {
    let user: ExternalAuthorizedUser = serde_json::from_slice(bytes)
        .map_err(|err| invalid("external_account_authorized_user credentials", err))?;
    if user.refresh_token.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "GCP external_account_authorized_user has an empty refresh_token",
        ));
    }
    let refresh_token = source.current_refresh_token(&user.refresh_token);
    let form = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("grant_type", "refresh_token")
        .append_pair("refresh_token", refresh_token.expose_secret())
        .finish();
    let mut headers = form_headers();
    headers.push(basic_auth(&user.client_id, Some(&user.client_secret)));
    let resp = credential_request(
        source.transport(),
        source.api_policy(user.universe_domain.as_deref()),
        "gcp-sts",
        &user.token_url,
        Method::POST,
        &headers,
        Some(form.into_bytes()),
    )
    .await?;
    let token = parse_oauth_access_token(&resp)?;
    // Workforce refresh tokens may be rotated: the new one replaces the file's in memory.
    source.remember_refresh_token(&user.refresh_token, &resp);
    Ok(token)
}

/// An `impersonated_service_account` file.
#[derive(Deserialize)]
struct ImpersonatedServiceAccount {
    service_account_impersonation_url: String,
    source_credentials: serde_json::Value,
    #[serde(default)]
    delegates: Vec<String>,
    #[serde(default)]
    universe_domain: Option<String>,
}

/// A token for an `impersonated_service_account` file: the source credentials' token
/// exchanged for the target service account's.
pub(super) async fn impersonated_service_account(
    source: &GcpAdcTokenSource,
    adc: &serde_json::Value,
) -> Result<AccessToken, LlmError> {
    let file = ImpersonatedServiceAccount::deserialize(adc)
        .map_err(|err| invalid("impersonated_service_account credentials", err))?;
    let kind = file
        .source_credentials
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if !matches!(
        kind,
        "authorized_user" | "service_account" | "external_account_authorized_user"
    ) {
        return Err(LlmError::auth_expired(format!(
            "GCP impersonated_service_account source_credentials type `{kind}` is not supported"
        )));
    }
    let source_token = source
        .user_or_service_token(&file.source_credentials)
        .await?;
    generate_access_token(
        source,
        source.api_policy(file.universe_domain.as_deref()),
        &file.service_account_impersonation_url,
        &source_token.token,
        &file.delegates,
        DEFAULT_LIFETIME_SECS,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impersonated_email_comes_from_the_url() {
        assert_eq!(
            impersonated_email(
                "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken"
            ),
            Some("sa@p.iam.gserviceaccount.com")
        );
        assert_eq!(
            impersonated_email("https://iamcredentials.googleapis.com/v1/x"),
            None
        );
    }

    #[test]
    fn subject_tokens_parse_as_text_or_a_json_field() {
        assert_eq!(
            parse_subject_token(b" tok\n", None)
                .unwrap()
                .expose_secret(),
            "tok"
        );
        let json = SubjectFormat {
            kind: Some("json".into()),
            subject_token_field_name: Some("access_token".into()),
        };
        assert_eq!(
            parse_subject_token(br#"{"access_token":"az"}"#, Some(&json))
                .unwrap()
                .expose_secret(),
            "az"
        );
        assert!(parse_subject_token(br#"{"other":"az"}"#, Some(&json)).is_err());
        assert!(parse_subject_token(b"  ", None).is_err());
    }
}
