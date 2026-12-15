//! GCP: Application Default Credentials and service-account JWTs.

mod external;

use super::{
    REDACTED, credential_request, form_headers, metadata_transport, now_epoch_secs,
    parse_oauth_access_token,
};
use crate::auth::{AccessToken, DynamicTokenSigner, TokenSource};
use crate::transport::HttpTransport;
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use connectllm_core::{BoxFuture, ErrorProvenance, LlmError, SecretString, TrustedHostPolicy};
use http::Method;
use rustls_pki_types::PrivatePkcs8KeyDer;
use rustls_pki_types::pem::{self, PemObject};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use zeroize::Zeroize;

#[derive(Clone, Deserialize, PartialEq, Eq)]
pub(crate) struct AuthorizedUserAdc {
    pub client_id: String,
    pub client_secret: String,
    pub refresh_token: String,
    #[serde(default)]
    pub token_uri: Option<String>,
}

impl std::fmt::Debug for AuthorizedUserAdc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthorizedUserAdc")
            .field("client_id", &self.client_id)
            .field("client_secret", &REDACTED)
            .field("refresh_token", &REDACTED)
            .field("token_uri", &self.token_uri)
            .finish()
    }
}

pub(crate) fn parse_authorized_user_adc(bytes: &[u8]) -> Result<AuthorizedUserAdc, LlmError> {
    serde_json::from_slice(bytes).map_err(|err| {
        LlmError::auth_expired(format!("invalid GCP authorized_user ADC JSON: {err}"))
    })
}

#[derive(Clone, Deserialize, PartialEq, Eq)]
pub(crate) struct ServiceAccountAdc {
    pub client_email: String,
    pub private_key: String,
    #[serde(default)]
    pub private_key_id: Option<String>,
    #[serde(default)]
    pub token_uri: Option<String>,
}

impl std::fmt::Debug for ServiceAccountAdc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServiceAccountAdc")
            .field("client_email", &self.client_email)
            .field("private_key", &REDACTED)
            .field("private_key_id", &self.private_key_id)
            .field("token_uri", &self.token_uri)
            .finish()
    }
}

pub(crate) fn parse_service_account_adc(bytes: &[u8]) -> Result<ServiceAccountAdc, LlmError> {
    let sa: ServiceAccountAdc = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::auth_expired(format!("invalid GCP service_account ADC JSON: {err}"))
    })?;
    if sa.client_email.trim().is_empty() || sa.private_key.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "GCP service_account JSON missing client_email or private_key",
        ));
    }
    Ok(sa)
}

pub(crate) fn parse_pem_pkcs8_der(pem: &str) -> Result<Vec<u8>, LlmError> {
    if pem.contains("BEGIN RSA PRIVATE KEY") {
        return Err(LlmError::auth_expired(
            "PKCS#1 RSA private key PEM is unsupported; expected PKCS#8 `BEGIN PRIVATE KEY`",
        ));
    }
    let key = PrivatePkcs8KeyDer::from_pem_slice(pem.as_bytes()).map_err(|err| {
        let message = match err {
            pem::Error::NoItemsFound => {
                "private key missing PKCS#8 `-----BEGIN PRIVATE KEY-----` header".to_string()
            }
            pem::Error::MissingSectionEnd { .. } => {
                "private key missing PKCS#8 `-----END PRIVATE KEY-----` footer".to_string()
            }
            pem::Error::Base64Decode(err) => {
                format!("invalid base64 inside PEM private key: {err}")
            }
            other => format!("invalid PEM private key: {other}"),
        };
        LlmError::auth_expired(message)
    })?;
    Ok(key.secret_pkcs8_der().to_vec())
}

pub(crate) fn sign_gcp_service_account_jwt(
    sa: &ServiceAccountAdc,
    scope: &str,
    now_epoch_secs: u64,
) -> Result<String, LlmError> {
    let mut der = parse_pem_pkcs8_der(&sa.private_key)?;
    let key_pair = RsaKeyPair::from_pkcs8(&der).map_err(|_| {
        LlmError::auth_expired("failed to parse PKCS#8 RSA private key for GCP service account JWT")
    });
    der.zeroize();
    let key_pair = key_pair?;

    let header = match sa
        .private_key_id
        .as_deref()
        .filter(|kid| !kid.trim().is_empty())
    {
        Some(kid) => json!({ "alg": "RS256", "typ": "JWT", "kid": kid }),
        None => json!({ "alg": "RS256", "typ": "JWT" }),
    };
    let aud = sa
        .token_uri
        .as_deref()
        .unwrap_or("https://oauth2.googleapis.com/token");
    let claims = json!({
        "iss": sa.client_email,
        "scope": scope,
        "aud": aud,
        "iat": now_epoch_secs,
        "exp": now_epoch_secs.saturating_add(3600),
    });

    let header_bytes = serde_json::to_vec(&header)
        .map_err(|err| LlmError::auth_expired(format!("failed to serialize JWT header: {err}")))?;
    let claims_bytes = serde_json::to_vec(&claims)
        .map_err(|err| LlmError::auth_expired(format!("failed to serialize JWT claims: {err}")))?;
    let signing_input = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(&header_bytes),
        URL_SAFE_NO_PAD.encode(&claims_bytes)
    );
    let rng = SystemRandom::new();
    let mut signature = vec![0u8; key_pair.public_modulus_len()];
    key_pair
        .sign(
            &RSA_PKCS1_SHA256,
            &rng,
            signing_input.as_bytes(),
            &mut signature,
        )
        .map_err(|_| LlmError::auth_expired("RSA PKCS1-SHA256 signature failed for GCP JWT"))?;
    Ok(format!(
        "{signing_input}.{}",
        URL_SAFE_NO_PAD.encode(&signature)
    ))
}

/// The OAuth scope every GCP token is requested for.
pub(crate) const CLOUD_PLATFORM: &str = "https://www.googleapis.com/auth/cloud-platform";
const GOOGLE_OAUTH_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const ADC_FILE: &str = "application_default_credentials.json";

/// Reads an environment variable. Tests pass their own lookup instead of the process's.
pub(crate) type Env<'a> = &'a (dyn Fn(&str) -> Option<String> + Sync);

fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn non_blank(value: String) -> Option<String> {
    (!value.trim().is_empty()).then_some(value)
}

/// GCP Application Default Credentials: an access token for the `cloud-platform` scope.
///
/// Each fetch tries, in order:
/// 1. `GOOGLE_OAUTH_ACCESS_TOKEN`, when set and not blank and Google has not rejected that
///    value. A refresh forced by a `401` sets the token aside, since a static token cannot
///    be refreshed, and the sources below serve every later fetch until the variable
///    changes. With none of them configured the error says the token was rejected.
/// 2. The ADC JSON file: the path given to [`with_adc_path`](Self::with_adc_path), else
///    `GOOGLE_APPLICATION_CREDENTIALS`, else the gcloud file
///    (`$CLOUDSDK_CONFIG/application_default_credentials.json`, or under
///    `~/.config/gcloud` on Unix and `%APPDATA%\gcloud` on Windows). A missing gcloud or
///    `with_adc_path` file falls through to the next step; a `GOOGLE_APPLICATION_CREDENTIALS`
///    file that cannot be read, or any file that is not valid, is an error. Supported `type`s:
///    - `authorized_user`: exchanged with its refresh token at `https://oauth2.googleapis.com`.
///    - `service_account`: an RS256-signed JWT assertion (PKCS#8 keys only) exchanged at
///      `https://oauth2.googleapis.com`.
///    - `external_account` (workload and workforce identity federation): a subject token read
///      from a file, fetched from a URL, or printed by an executable (only when
///      `GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES=1`), exchanged at the Security Token
///      Service, then optionally exchanged for a service account's token through
///      `service_account_impersonation_url`. An AWS-sourced file (`environment_id: "aws1"`)
///      signs an STS `GetCallerIdentity` request as the subject token, with the region and
///      credentials from the environment or the EC2 instance metadata service.
///    - `external_account_authorized_user`: a workforce refresh token exchanged at its
///      `token_url`.
///    - `impersonated_service_account`: a token for the target service account, obtained with
///      the `source_credentials` (any of `authorized_user`, `service_account` or
///      `external_account_authorized_user`) through IAM Credentials `generateAccessToken`.
///
///    Token requests go only to Google hosts over HTTPS: `oauth2.googleapis.com` for user and
///    service-account files, and `*.googleapis.com` (or `*.` the file's `universe_domain`) for
///    STS, impersonation and workforce refresh. A URL-sourced subject token may come from
///    the URL's own host over HTTPS, from loopback, or over plain HTTP from the link-local
///    metadata address `169.254.169.254` (Azure IMDS, for Azure-hosted workloads).
/// 3. The metadata server, only when enabled with [`with_gce_metadata`](Self::with_gce_metadata)
///    or `CONNECTLLM_GCP_METADATA=1`. It is reached without any HTTP proxy.
///
/// A refresh token that Google rotates (`authorized_user` and
/// `external_account_authorized_user`) replaces the file's in memory for later refreshes; the
/// file is never written, as in the google-auth libraries.
///
/// Tokens from files carry their `quota_project_id` as the `x-goog-user-project` header;
/// `GOOGLE_CLOUD_QUOTA_PROJECT` overrides it for every source. Each token reports the
/// lifetime Google gives it, so [`DynamicTokenSigner`] refreshes it about five minutes before
/// it expires.
///
/// Errors are `LlmError::AuthExpired`. The source does not cache; use
/// [`into_signer`](Self::into_signer) for a caching signer.
pub struct GcpAdcTokenSource {
    transport: HttpTransport,
    adc_path: Option<PathBuf>,
    metadata_url: Option<String>,
    /// Refresh tokens Google rotated, keyed by the SHA-256 of the refresh token in the
    /// credentials file they replace. The file is read on every fetch and never written, so a
    /// rotated token lives here for the life of the source; a file with a new refresh token
    /// (after a fresh sign-in) starts over.
    rotated_refresh_tokens: Mutex<HashMap<[u8; 32], SecretString>>,
    /// The SHA-256 of the `GOOGLE_OAUTH_ACCESS_TOKEN` value Google last rejected. A static
    /// token cannot be refreshed, so once it is rejected the other credential sources serve
    /// every fetch until the variable holds a different value.
    rejected_env_token: Mutex<Option<[u8; 32]>>,
    /// Also allow loopback hosts for Google token endpoints, for tests with local fakes.
    pub(crate) loopback_endpoints: bool,
}

impl GcpAdcTokenSource {
    /// A token source that sends token requests through `transport`. The metadata server
    /// source is on when `CONNECTLLM_GCP_METADATA` is `1` or `true`.
    pub fn new(transport: HttpTransport) -> Self {
        let env_meta = std::env::var("CONNECTLLM_GCP_METADATA")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
            .unwrap_or(false);
        let mut s = Self {
            transport,
            adc_path: None,
            metadata_url: None,
            rotated_refresh_tokens: Mutex::new(HashMap::new()),
            rejected_env_token: Mutex::new(None),
            loopback_endpoints: false,
        };
        if env_meta {
            s = s.with_gce_metadata();
        }
        s
    }

    /// Reads the ADC JSON from `path` instead of `GOOGLE_APPLICATION_CREDENTIALS` or the
    /// gcloud file. A missing file falls through to the metadata server.
    pub fn with_adc_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.adc_path = Some(path.into());
        self
    }

    /// Falls back to the GCE / Cloud Run / GKE metadata server
    /// (`http://metadata.google.internal`) for the default service account's token.
    pub fn with_gce_metadata(mut self) -> Self {
        self.metadata_url = Some(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
                .to_string(),
        );
        self
    }

    /// Falls back to the metadata token endpoint at `url`, for tests. Any host other than
    /// `metadata.google.internal` is only allowed when it is a loopback address.
    pub fn with_metadata_url(mut self, url: impl Into<String>) -> Self {
        self.metadata_url = Some(url.into());
        self
    }

    /// A bearer signer that caches each token until about five minutes before the lifetime
    /// Google reports, and at most 50 minutes when no lifetime is known.
    pub fn into_signer(self, policy: TrustedHostPolicy) -> DynamicTokenSigner {
        DynamicTokenSigner::bearer(Arc::new(self), policy).with_ttl(Duration::from_secs(3000))
    }

    /// Hosts allowed for `hosts`, plus loopback in tests.
    fn policy<S: Into<String>>(&self, hosts: impl IntoIterator<Item = S>) -> TrustedHostPolicy {
        let mut hosts: Vec<String> = hosts.into_iter().map(Into::into).collect();
        if self.loopback_endpoints {
            hosts.extend(TrustedHostPolicy::localhost_only().allowed_hosts);
        }
        TrustedHostPolicy::https_hosts(hosts)
    }

    /// The policy for Google's OAuth endpoint.
    pub(crate) fn oauth_policy(&self) -> TrustedHostPolicy {
        self.policy(["oauth2.googleapis.com"])
    }

    /// The policy for STS, IAM Credentials and workforce endpoints in `universe`.
    pub(crate) fn api_policy(&self, universe: Option<&str>) -> TrustedHostPolicy {
        let universe = universe
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .unwrap_or("googleapis.com");
        self.policy(["*.googleapis.com".to_string(), format!("*.{universe}")])
    }

    pub(crate) fn transport(&self) -> &HttpTransport {
        &self.transport
    }

    /// The refresh token to send for `file_token`, the one in the credentials file: the token
    /// Google last rotated it to, or `file_token` itself.
    pub(crate) fn current_refresh_token(&self, file_token: &str) -> SecretString {
        let key = crate::crypto::sha256(file_token.as_bytes());
        self.rotated_refresh_tokens
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&key)
            .cloned()
            .unwrap_or_else(|| SecretString::from(file_token))
    }

    /// Records the refresh token a token response returned, if any, as the replacement for
    /// `file_token` in later refreshes. Google may rotate refresh tokens; the google-auth
    /// libraries keep the new one in memory and do not write it back to the file, and so does
    /// this source.
    pub(crate) fn remember_refresh_token(&self, file_token: &str, response: &[u8]) {
        #[derive(Deserialize)]
        struct Rotated {
            #[serde(default)]
            refresh_token: Option<String>,
        }
        let Some(rotated) = serde_json::from_slice::<Rotated>(response)
            .ok()
            .and_then(|r| r.refresh_token)
            .filter(|t| !t.trim().is_empty())
        else {
            return;
        };
        let key = crate::crypto::sha256(file_token.as_bytes());
        let mut tokens = self
            .rotated_refresh_tokens
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if rotated == file_token {
            tokens.remove(&key);
        } else {
            tokens.insert(key, SecretString::from(rotated));
        }
    }

    /// The ADC file's bytes, or `None` when there is no file to use.
    async fn read_adc(&self, env: Env<'_>) -> Result<Option<Vec<u8>>, LlmError> {
        async fn optional(path: &std::path::Path) -> Result<Option<Vec<u8>>, LlmError> {
            match tokio::fs::read(path).await {
                Ok(bytes) => Ok(Some(bytes)),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(err) => Err(LlmError::auth_expired(format!(
                    "cannot read GCP ADC file `{}`: {err}",
                    path.display()
                ))),
            }
        }
        if let Some(path) = &self.adc_path {
            return optional(path).await;
        }
        if let Some(path) = env("GOOGLE_APPLICATION_CREDENTIALS").and_then(non_blank) {
            return tokio::fs::read(&path).await.map(Some).map_err(|err| {
                LlmError::auth_expired(format!(
                    "cannot read GOOGLE_APPLICATION_CREDENTIALS `{path}`: {err}"
                ))
            });
        }
        match well_known_adc_path(env) {
            Some(path) => optional(&path).await,
            None => Ok(None),
        }
    }

    /// A token for the parsed ADC file, and its quota project.
    async fn adc_token(
        &self,
        adc: &serde_json::Value,
        env: Env<'_>,
    ) -> Result<(AccessToken, Option<String>), LlmError> {
        let quota = adc
            .get("quota_project_id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .and_then(non_blank);
        let kind = adc
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("authorized_user");
        let token = match kind {
            "external_account" => external::exchange(self, adc, env).await?,
            "impersonated_service_account" => {
                external::impersonated_service_account(self, adc).await?
            }
            _ => self.user_or_service_token(adc).await?,
        };
        Ok((token, quota))
    }

    /// A token for an `authorized_user`, `service_account` or
    /// `external_account_authorized_user` file: the credential types that can also be the
    /// source of an impersonated service account.
    pub(crate) async fn user_or_service_token(
        &self,
        adc: &serde_json::Value,
    ) -> Result<AccessToken, LlmError> {
        let kind = adc
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("authorized_user");
        let bytes = serde_json::to_vec(adc)
            .map_err(|err| LlmError::auth_expired(format!("invalid GCP ADC JSON: {err}")))?;
        // The refresh token in the file, for user credentials whose refresh token Google may
        // rotate.
        let mut file_refresh_token = None;
        let (token_url, form_body) = match kind {
            "authorized_user" => {
                let adc = parse_authorized_user_adc(&bytes)?;
                let refresh_token = self.current_refresh_token(&adc.refresh_token);
                let token_url = adc
                    .token_uri
                    .unwrap_or_else(|| GOOGLE_OAUTH_TOKEN_URL.to_string());
                let form_body: String = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("client_id", &adc.client_id)
                    .append_pair("client_secret", &adc.client_secret)
                    .append_pair("refresh_token", refresh_token.expose_secret())
                    .append_pair("grant_type", "refresh_token")
                    .finish();
                file_refresh_token = Some(adc.refresh_token);
                (token_url, form_body)
            }
            "service_account" => {
                let sa = parse_service_account_adc(&bytes)?;
                let jwt = sign_gcp_service_account_jwt(&sa, CLOUD_PLATFORM, now_epoch_secs())?;
                let token_url = sa
                    .token_uri
                    .unwrap_or_else(|| GOOGLE_OAUTH_TOKEN_URL.to_string());
                let form_body: String = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer")
                    .append_pair("assertion", &jwt)
                    .finish();
                (token_url, form_body)
            }
            "external_account_authorized_user" => {
                return external::refresh_authorized_user(self, &bytes).await;
            }
            other => {
                return Err(LlmError::auth_expired(format!(
                    "unsupported GCP ADC credential type `{other}`"
                )));
            }
        };
        let resp = credential_request(
            &self.transport,
            self.oauth_policy(),
            "gcp-oauth",
            &token_url,
            Method::POST,
            &form_headers(),
            Some(form_body.into_bytes()),
        )
        .await?;
        let token = parse_oauth_access_token(&resp)?;
        if let Some(file_token) = &file_refresh_token {
            self.remember_refresh_token(file_token, &resp);
        }
        Ok(token)
    }

    pub(crate) async fn fetch_with_env(
        &self,
        force_refresh: bool,
        env: Env<'_>,
    ) -> Result<AccessToken, LlmError> {
        let quota_override = env("GOOGLE_CLOUD_QUOTA_PROJECT").and_then(non_blank);
        // A forced refresh means Google rejected the last token. A static environment token
        // cannot be refreshed, so it is set aside until the variable changes and the other
        // sources (ADC file, metadata server) take over.
        let mut static_token_rejected = false;
        if let Some(tok) = env("GOOGLE_OAUTH_ACCESS_TOKEN").and_then(non_blank) {
            let digest = crate::crypto::sha256(tok.as_bytes());
            let mut rejected = self
                .rejected_env_token
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if force_refresh {
                *rejected = Some(digest);
            }
            static_token_rejected = *rejected == Some(digest);
            drop(rejected);
            if !static_token_rejected {
                return with_quota_project(AccessToken::new(tok), quota_override);
            }
        }

        if let Some(bytes) = self.read_adc(env).await? {
            let adc: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|err| LlmError::auth_expired(format!("invalid GCP ADC JSON: {err}")))?;
            let (token, quota) = self.adc_token(&adc, env).await?;
            return with_quota_project(token, quota_override.or(quota));
        }

        // GCE/Cloud Run metadata fallback (explicitly opt-in; locked to metadata.google.internal or loopback)
        if let Some(meta_url) = &self.metadata_url {
            let parsed_uri: http::Uri =
                meta_url.parse().map_err(|err| LlmError::InvalidRequest {
                    message: format!("invalid GCP metadata URL `{meta_url}`: {err}"),
                    provenance: Box::new(ErrorProvenance::for_endpoint("gcp-adc")),
                })?;
            let host = parsed_uri.host().unwrap_or_default().to_ascii_lowercase();
            let policy = if host == "metadata.google.internal" {
                TrustedHostPolicy::gce_metadata_only()
            } else {
                TrustedHostPolicy::localhost_only()
            };
            let headers = vec![("Metadata-Flavor".to_string(), "Google".to_string())];
            let resp = credential_request(
                &metadata_transport()?,
                policy,
                "gcp-metadata",
                meta_url,
                Method::GET,
                &headers,
                None,
            )
            .await?;
            return with_quota_project(parse_oauth_access_token(&resp)?, quota_override);
        }

        if static_token_rejected {
            return Err(LlmError::AuthExpired {
                message: "GOOGLE_OAUTH_ACCESS_TOKEN was rejected (it has expired or been revoked) \
                    and no other GCP credential source is configured; set a fresh token, \
                    point GOOGLE_APPLICATION_CREDENTIALS at a credentials file, run \
                    `gcloud auth application-default login`, or enable the metadata server \
                    with CONNECTLLM_GCP_METADATA=1"
                    .into(),
                provenance: Box::new(ErrorProvenance::for_endpoint("gcp-adc")),
            });
        }
        Err(LlmError::AuthExpired {
            message: "no GCP access token, ADC credentials file or metadata server available"
                .into(),
            provenance: Box::new(ErrorProvenance::for_endpoint("gcp-adc")),
        })
    }
}

/// The gcloud ADC file: under `CLOUDSDK_CONFIG` when set, else `%APPDATA%\gcloud` on Windows
/// and `~/.config/gcloud` elsewhere.
pub(crate) fn well_known_adc_path(env: Env<'_>) -> Option<PathBuf> {
    if let Some(dir) = env("CLOUDSDK_CONFIG").and_then(non_blank) {
        return Some(PathBuf::from(dir).join(ADC_FILE));
    }
    if cfg!(windows) {
        env("APPDATA")
            .and_then(non_blank)
            .map(|dir| PathBuf::from(dir).join("gcloud").join(ADC_FILE))
    } else {
        env("HOME").and_then(non_blank).map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("gcloud")
                .join(ADC_FILE)
        })
    }
}

/// Adds `x-goog-user-project` when there is a quota project.
fn with_quota_project(
    token: AccessToken,
    project: Option<String>,
) -> Result<AccessToken, LlmError> {
    let Some(project) = project else {
        return Ok(token);
    };
    let value = http::HeaderValue::from_str(project.trim())
        .map_err(|_| LlmError::auth_expired(format!("invalid GCP quota project id `{project}`")))?;
    Ok(token.with_header(http::HeaderName::from_static("x-goog-user-project"), value))
}

impl TokenSource for GcpAdcTokenSource {
    fn fetch_token<'a>(
        &'a self,
        force_refresh: bool,
    ) -> BoxFuture<'a, Result<SecretString, LlmError>> {
        Box::pin(async move { Ok(self.fetch_access_token(force_refresh).await?.token) })
    }

    fn fetch_access_token<'a>(
        &'a self,
        force_refresh: bool,
    ) -> BoxFuture<'a, Result<AccessToken, LlmError>> {
        Box::pin(self.fetch_with_env(force_refresh, &process_env))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::encoding::AsDer;
    use aws_lc_rs::rsa::{KeySize, PrivateDecryptingKey};
    use aws_lc_rs::signature::{RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey};
    use base64::engine::general_purpose::STANDARD;

    #[test]
    fn gcp_service_account_rs256_jwt_roundtrip_verifies() {
        let key = PrivateDecryptingKey::generate(KeySize::Rsa2048).expect("rsa keygen");
        let pkcs8 = key.as_der().expect("pkcs8 der");
        let pub_der = key.public_key().as_der().expect("spki der");

        let pem = format!(
            "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n",
            STANDARD.encode(pkcs8.as_ref())
        );
        let sa_json = serde_json::json!({
            "type": "service_account",
            "client_email": "svc@example.iam.gserviceaccount.com",
            "private_key": pem,
            "private_key_id": "kid-123",
            "token_uri": "https://oauth2.googleapis.com/token"
        });
        let sa = parse_service_account_adc(sa_json.to_string().as_bytes()).unwrap();
        let jwt = sign_gcp_service_account_jwt(
            &sa,
            "https://www.googleapis.com/auth/cloud-platform",
            1_700_000_000,
        )
        .unwrap();

        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);
        let header: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[0]).unwrap()).unwrap();
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["kid"], "kid-123");

        let claims: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[1]).unwrap()).unwrap();
        assert_eq!(claims["iss"], "svc@example.iam.gserviceaccount.com");
        assert_eq!(claims["exp"], 1_700_003_600);

        let signing_input = format!("{}.{}", parts[0], parts[1]);
        let sig = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        let verifier = UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, pub_der.as_ref());
        verifier.verify(signing_input.as_bytes(), &sig).unwrap();
    }

    #[test]
    fn pem_pkcs8_der_extraction_and_errors() {
        let der: Vec<u8> = (0u8..=200).collect();
        let b64 = STANDARD.encode(&der);
        let wrapped: Vec<&str> = b64
            .as_bytes()
            .chunks(64)
            .map(|chunk| std::str::from_utf8(chunk).unwrap())
            .collect();
        let pem = format!(
            "Bag Attributes\r\n-----BEGIN PRIVATE KEY-----\r\n{}\r\n-----END PRIVATE KEY-----\r\n",
            wrapped.join("\r\n")
        );
        assert_eq!(parse_pem_pkcs8_der(&pem).unwrap(), der);
        let unix = format!(
            "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----",
            wrapped.join("\n")
        );
        assert_eq!(parse_pem_pkcs8_der(&unix).unwrap(), der);

        let message = |pem: &str| match parse_pem_pkcs8_der(pem).unwrap_err() {
            LlmError::AuthExpired { message, .. } => message,
            other => panic!("unexpected error {other:?}"),
        };
        assert!(
            message(&format!(
                "-----BEGIN RSA PRIVATE KEY-----\n{b64}\n-----END RSA PRIVATE KEY-----\n"
            ))
            .contains("PKCS#1")
        );
        assert!(message(&format!(
            "-----BEGIN ENCRYPTED PRIVATE KEY-----\n{b64}\n-----END ENCRYPTED PRIVATE KEY-----\n"
        ))
        .contains("`-----BEGIN PRIVATE KEY-----` header"));
        assert!(message("not a key").contains("`-----BEGIN PRIVATE KEY-----` header"));
        assert!(
            message(&format!("-----BEGIN PRIVATE KEY-----\n{b64}\n"))
                .contains("`-----END PRIVATE KEY-----` footer")
        );
        assert!(
            message("-----BEGIN PRIVATE KEY-----\n!!!!\n-----END PRIVATE KEY-----\n")
                .contains("invalid base64")
        );
    }
}
