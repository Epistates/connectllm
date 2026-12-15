//! Azure: the Microsoft Entra ID token source.

use super::pinned_tls::{Thumbprint, thumbprint_pinned_transport};
use super::{credential_request, form_headers, metadata_transport, parse_oauth_access_token};
use crate::auth::{AccessToken, TokenSource};
use crate::transport::HttpTransport;
use connectllm_core::{BoxFuture, LlmError, SecretString, TrustedHostPolicy};
use http::Method;
use std::path::PathBuf;

const DEFAULT_AUTHORITY: &str = "https://login.microsoftonline.com";
const IMDS_TOKEN_URL: &str = "http://169.254.169.254/metadata/identity/oauth2/token";
const JWT_BEARER_ASSERTION: &str = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer";
const IMDS_API_VERSION: &str = "2019-08-18";
const APP_SERVICE_API_VERSION: &str = "2019-08-01";
/// The Azure Arc API version the Azure SDKs send
/// (<https://learn.microsoft.com/azure/azure-arc/servers/managed-identity-authentication>).
const ARC_API_VERSION: &str = "2020-06-01";
/// The only API version Service Fabric's managed identity endpoint documents
/// (<https://learn.microsoft.com/azure/service-fabric/how-to-managed-identity-service-fabric-app-code>).
const SERVICE_FABRIC_API_VERSION: &str = "2019-07-01-preview";
/// The largest Azure Arc key file the agent writes and the SDKs accept.
const ARC_KEY_FILE_MAX_BYTES: u64 = 4096;

/// Reads an environment variable. Tests pass their own lookup instead of the process's.
pub(crate) type Env<'a> = &'a (dyn Fn(&str) -> Option<String> + Sync);

fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn non_blank(value: String) -> Option<String> {
    (!value.trim().is_empty()).then_some(value)
}

enum Credential {
    /// An app registration's client secret.
    ClientSecret {
        tenant_id: String,
        client_id: String,
        client_secret: SecretString,
    },
    /// A federated token file used as the client assertion (AKS workload identity).
    WorkloadIdentity {
        tenant_id: String,
        client_id: String,
        token_file: PathBuf,
    },
    /// The host's managed identity, from Service Fabric, App Service / Functions / Container
    /// Apps, Azure Arc or the VM instance metadata service (see [`ManagedIdentitySource`]).
    ManagedIdentity {
        client_id: Option<String>,
        imds_url: String,
    },
}

/// Where the host's managed identity is served, chosen from the environment in the order the
/// Azure SDKs use: Service Fabric, App Service (Functions, Container Apps), Azure Arc, then
/// the VM instance metadata service.
enum ManagedIdentitySource {
    /// `IDENTITY_ENDPOINT`, `IDENTITY_HEADER` and `IDENTITY_SERVER_THUMBPRINT`.
    ServiceFabric {
        endpoint: String,
        secret: SecretString,
        thumbprint: Thumbprint,
    },
    /// `IDENTITY_ENDPOINT` and `IDENTITY_HEADER`.
    AppService {
        endpoint: String,
        header: SecretString,
    },
    /// `IDENTITY_ENDPOINT` and `IMDS_ENDPOINT`, set by the Azure Connected Machine agent.
    Arc { endpoint: String },
    /// The instance metadata service.
    Imds { url: String },
}

impl ManagedIdentitySource {
    fn detect(imds_url: &str, env: Env<'_>) -> Result<Self, LlmError> {
        let var = |name: &str| env(name).and_then(non_blank);
        let Some(endpoint) = var("IDENTITY_ENDPOINT") else {
            return Ok(Self::Imds {
                url: imds_url.to_string(),
            });
        };
        if let Some(header) = var("IDENTITY_HEADER") {
            let header = SecretString::from(header);
            return Ok(match var("IDENTITY_SERVER_THUMBPRINT") {
                Some(thumbprint) => Self::ServiceFabric {
                    endpoint,
                    secret: header,
                    thumbprint: Thumbprint::parse(&thumbprint)?,
                },
                None => Self::AppService { endpoint, header },
            });
        }
        if var("IMDS_ENDPOINT").is_some() {
            return Ok(Self::Arc { endpoint });
        }
        Err(LlmError::auth_expired(
            "IDENTITY_ENDPOINT is set without IDENTITY_HEADER (App Service, Service Fabric) or IMDS_ENDPOINT (Azure Arc); this managed identity environment is not supported",
        ))
    }
}

/// Fails unless an Azure Arc token response names the user-assigned identity `client_id`
/// asked for. Agents without user-assigned identity support ignore `client_id` and return the
/// system-assigned identity's token, so the Azure SDKs refuse a response that does not echo
/// it back.
fn confirm_arc_identity(resp: &[u8], client_id: &str) -> Result<(), LlmError> {
    let echoed = serde_json::from_slice::<serde_json::Value>(resp)
        .ok()
        .and_then(|v| {
            v.get("client_id")
                .and_then(|id| id.as_str())
                .map(str::to_string)
        });
    if echoed.is_some_and(|id| id.eq_ignore_ascii_case(client_id)) {
        Ok(())
    } else {
        Err(LlmError::auth_expired(
            "Azure Arc did not confirm the requested user-assigned managed identity in the token response; the agent likely does not support user-assigned identities and returned the system-assigned identity",
        ))
    }
}

/// Microsoft Entra ID tokens for Azure OpenAI and Microsoft Foundry.
///
/// Each fetch returns `AZURE_ACCESS_TOKEN` when it is set and not blank, unless the caller
/// forces a refresh. Otherwise it uses one of three credentials:
///
/// - **Client secret** ([`new`](Self::new)): the OAuth 2.0 client-credentials grant at
///   `{authority}/{tenant_id}/oauth2/v2.0/token`.
/// - **Workload identity** ([`workload_identity`](Self::workload_identity),
///   [`workload_identity_from_env`](Self::workload_identity_from_env)): the same grant, with the
///   Kubernetes service account token in `AZURE_FEDERATED_TOKEN_FILE` as a JWT client
///   assertion. The file is read again on every fetch, because the kubelet rotates it.
/// - **Managed identity** ([`managed_identity`](Self::managed_identity)), from the first
///   source the environment names, in the Azure SDKs' order:
///   - **Service Fabric** (`IDENTITY_ENDPOINT`, `IDENTITY_HEADER` and
///     `IDENTITY_SERVER_THUMBPRINT`): a `GET` to the HTTPS endpoint with
///     `api-version=2019-07-01-preview` and the `Secret` header. The endpoint's self-signed
///     certificate is trusted only when the SHA-1 of its DER matches the thumbprint; the chain
///     and host name are not checked, as in the Azure SDKs. The identity is the cluster's, so a
///     client id is refused.
///   - **App Service, Functions, Container Apps** (`IDENTITY_ENDPOINT` and
///     `IDENTITY_HEADER`): a `GET` with `api-version=2019-08-01` and the `X-IDENTITY-HEADER`
///     header.
///   - **Azure Arc** (`IDENTITY_ENDPOINT` and `IMDS_ENDPOINT`, on Linux and Windows): a `GET`
///     to the loopback agent with `api-version=2020-06-01` and `Metadata: true`, answered with
///     `401` and `WWW-Authenticate: Basic realm=<key file>`. The key file must be a `.key`
///     file directly in `/var/opt/azcmagent/tokens` (Linux) or
///     `%ProgramData%\AzureConnectedMachineAgent\Tokens` (Windows), symbolic links resolved,
///     of at most 4096 bytes; its content is sent back as `Authorization: Basic <key>`. A
///     user-assigned identity (an Arc preview) is accepted only when the response echoes its
///     `client_id`, since older agents return the system identity instead.
///   - Otherwise the instance metadata service at
///     `http://169.254.169.254/metadata/identity/oauth2/token` with `api-version=2019-08-18`
///     and `Metadata: true`.
///
///   A user-assigned identity is chosen by client id
///   ([`with_managed_identity_client_id`](Self::with_managed_identity_client_id), else
///   `AZURE_CLIENT_ID`). Managed identity requests bypass any HTTP proxy, and go only to the
///   link-local metadata address, loopback, or the HTTPS host `IDENTITY_ENDPOINT` names.
///
/// The authority is `https://login.microsoftonline.com` unless `AZURE_AUTHORITY_HOST` or
/// [`with_authority_host`](Self::with_authority_host) names a sovereign cloud such as
/// `https://login.microsoftonline.us` or `https://login.chinacloudapi.cn`; token requests go
/// only to that host over HTTPS.
///
/// The scope defaults to [`COGNITIVE_SERVICES_SCOPE`](Self::COGNITIVE_SERVICES_SCOPE), which
/// Azure OpenAI and Azure AI services accept on every API version. Microsoft's current
/// guidance for the Azure OpenAI v1 API and Foundry project endpoints is
/// [`AI_FOUNDRY_SCOPE`](Self::AI_FOUNDRY_SCOPE); choose it with
/// [`with_scope`](Self::with_scope). Each token reports its lifetime, so a
/// `DynamicTokenSigner` refreshes it about five minutes before it expires.
pub struct AzureEntraTokenSource {
    transport: HttpTransport,
    credential: Credential,
    scope: String,
    authority_host: String,
    /// Also allow loopback hosts for the authority, for tests with local fakes.
    pub(crate) loopback_endpoints: bool,
    /// The Azure Arc key file directory, instead of the platform's, for tests.
    pub(crate) arc_key_dir: Option<PathBuf>,
}

impl AzureEntraTokenSource {
    /// The Azure AI services scope, accepted by Azure OpenAI on every API version.
    pub const COGNITIVE_SERVICES_SCOPE: &str = "https://cognitiveservices.azure.com/.default";
    /// The Microsoft Foundry scope, recommended for the Azure OpenAI v1 API
    /// (`/openai/v1/`) and Foundry project endpoints.
    pub const AI_FOUNDRY_SCOPE: &str = "https://ai.azure.com/.default";

    fn with_credential(transport: HttpTransport, credential: Credential) -> Self {
        Self {
            transport,
            credential,
            scope: Self::COGNITIVE_SERVICES_SCOPE.to_string(),
            authority_host: process_env("AZURE_AUTHORITY_HOST")
                .and_then(non_blank)
                .unwrap_or_else(|| DEFAULT_AUTHORITY.to_string()),
            loopback_endpoints: false,
            arc_key_dir: None,
        }
    }

    /// A token source for the app registration `client_id` in `tenant_id`, authenticating with
    /// `client_secret` and requesting [`COGNITIVE_SERVICES_SCOPE`](Self::COGNITIVE_SERVICES_SCOPE)
    /// (see [`with_scope`](Self::with_scope)).
    pub fn new(
        transport: HttpTransport,
        tenant_id: impl Into<String>,
        client_id: impl Into<String>,
        client_secret: impl Into<SecretString>,
    ) -> Self {
        Self::with_credential(
            transport,
            Credential::ClientSecret {
                tenant_id: tenant_id.into(),
                client_id: client_id.into(),
                client_secret: client_secret.into(),
            },
        )
    }

    /// A workload identity token source: the app registration or user-assigned identity
    /// `client_id` in `tenant_id`, asserting the federated token in `token_file`.
    pub fn workload_identity(
        transport: HttpTransport,
        tenant_id: impl Into<String>,
        client_id: impl Into<String>,
        token_file: impl Into<PathBuf>,
    ) -> Self {
        Self::with_credential(
            transport,
            Credential::WorkloadIdentity {
                tenant_id: tenant_id.into(),
                client_id: client_id.into(),
                token_file: token_file.into(),
            },
        )
    }

    /// A workload identity token source from the variables the AKS workload identity webhook
    /// injects: `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_FEDERATED_TOKEN_FILE` and
    /// optionally `AZURE_AUTHORITY_HOST`.
    ///
    /// # Errors
    ///
    /// [`LlmError::AuthExpired`] naming the first variable that is unset or blank.
    pub fn workload_identity_from_env(transport: HttpTransport) -> Result<Self, LlmError> {
        let var = |name: &str| {
            process_env(name)
                .and_then(non_blank)
                .ok_or_else(|| LlmError::auth_expired(format!("{name} is not set")))
        };
        Ok(Self::workload_identity(
            transport,
            var("AZURE_TENANT_ID")?,
            var("AZURE_CLIENT_ID")?,
            var("AZURE_FEDERATED_TOKEN_FILE")?,
        ))
    }

    /// A managed identity token source for the host's system-assigned identity, or the
    /// user-assigned identity named by `AZURE_CLIENT_ID`.
    pub fn managed_identity(transport: HttpTransport) -> Self {
        Self::with_credential(
            transport,
            Credential::ManagedIdentity {
                client_id: None,
                imds_url: IMDS_TOKEN_URL.to_string(),
            },
        )
    }

    /// Uses the user-assigned managed identity with `client_id`. Only managed identity
    /// sources use it.
    pub fn with_managed_identity_client_id(mut self, client_id: impl Into<String>) -> Self {
        if let Credential::ManagedIdentity { client_id: id, .. } = &mut self.credential {
            *id = Some(client_id.into());
        }
        self
    }

    /// Uses the instance metadata token endpoint at `url`, for tests. Any host other than
    /// `169.254.169.254` is only allowed when it is a loopback address.
    pub fn with_imds_url(mut self, url: impl Into<String>) -> Self {
        if let Credential::ManagedIdentity { imds_url, .. } = &mut self.credential {
            *imds_url = url.into();
        }
        self
    }

    /// Requests `scope` instead of [`COGNITIVE_SERVICES_SCOPE`](Self::COGNITIVE_SERVICES_SCOPE),
    /// for example [`AI_FOUNDRY_SCOPE`](Self::AI_FOUNDRY_SCOPE). Managed identity requests the
    /// scope's resource (the scope without `/.default`).
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = scope.into();
        self
    }

    /// Sends client-secret and workload identity requests to the authority `host` (an
    /// `https://` URL, such as `https://login.microsoftonline.us`) instead of
    /// `AZURE_AUTHORITY_HOST` or `https://login.microsoftonline.com`.
    pub fn with_authority_host(mut self, host: impl Into<String>) -> Self {
        self.authority_host = host.into();
        self
    }

    pub(crate) fn build_token_form_body(&self) -> String {
        let mut form = url::form_urlencoded::Serializer::new(String::new());
        match &self.credential {
            Credential::ClientSecret {
                client_id,
                client_secret,
                ..
            } => {
                form.append_pair("client_id", client_id)
                    .append_pair("client_secret", client_secret.expose_secret());
            }
            Credential::WorkloadIdentity { client_id, .. } => {
                form.append_pair("client_id", client_id);
            }
            Credential::ManagedIdentity { .. } => {}
        }
        form.append_pair("scope", &self.scope)
            .append_pair("grant_type", "client_credentials")
            .finish()
    }

    #[cfg(test)]
    pub(crate) fn parse_entra_token_response(bytes: &[u8]) -> Result<SecretString, LlmError> {
        parse_oauth_access_token(bytes).map(|t| t.token)
    }

    /// The authority's token URL for `tenant_id`, and the policy that pins it.
    fn authority(&self, tenant_id: &str) -> Result<(String, TrustedHostPolicy), LlmError> {
        let base = self.authority_host.trim().trim_end_matches('/');
        let policy = TrustedHostPolicy::for_base_url(base)?;
        if !base.starts_with("https://") && !self.loopback_endpoints {
            return Err(LlmError::invalid_request(format!(
                "Azure authority host `{base}` must use https"
            )));
        }
        let tenant = tenant_id.trim();
        if tenant.is_empty()
            || !tenant
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
        {
            return Err(LlmError::invalid_request(format!(
                "invalid Azure tenant id `{tenant_id}`"
            )));
        }
        Ok((format!("{base}/{tenant}/oauth2/v2.0/token"), policy))
    }

    async fn client_credentials(
        &self,
        tenant_id: &str,
        assertion: Option<SecretString>,
    ) -> Result<AccessToken, LlmError> {
        let (url, policy) = self.authority(tenant_id)?;
        let mut body = self.build_token_form_body();
        if let Some(assertion) = assertion {
            body.push('&');
            body.push_str(
                &url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("client_assertion_type", JWT_BEARER_ASSERTION)
                    .append_pair("client_assertion", assertion.expose_secret())
                    .finish(),
            );
        }
        let resp = credential_request(
            &self.transport,
            policy,
            "azure-entra",
            &url,
            Method::POST,
            &form_headers(),
            Some(body.into_bytes()),
        )
        .await?;
        parse_oauth_access_token(&resp)
    }

    async fn managed_identity_token(
        &self,
        client_id: Option<&str>,
        imds_url: &str,
        env: Env<'_>,
    ) -> Result<AccessToken, LlmError> {
        let resource = self
            .scope
            .strip_suffix("/.default")
            .unwrap_or(&self.scope)
            .to_string();
        let client_id = client_id
            .map(str::to_string)
            .or_else(|| env("AZURE_CLIENT_ID").and_then(non_blank));
        let source = ManagedIdentitySource::detect(imds_url, env)?;
        let (base, api_version) = match &source {
            ManagedIdentitySource::ServiceFabric { endpoint, .. } => {
                (endpoint.as_str(), SERVICE_FABRIC_API_VERSION)
            }
            ManagedIdentitySource::AppService { endpoint, .. } => {
                (endpoint.as_str(), APP_SERVICE_API_VERSION)
            }
            ManagedIdentitySource::Arc { endpoint } => (endpoint.as_str(), ARC_API_VERSION),
            ManagedIdentitySource::Imds { url } => (url.as_str(), IMDS_API_VERSION),
        };
        let mut url = url::Url::parse(base).map_err(|err| {
            LlmError::invalid_request(format!("invalid managed identity endpoint `{base}`: {err}"))
        })?;
        if client_id.is_some() && matches!(source, ManagedIdentitySource::ServiceFabric { .. }) {
            // The identity is set by the cluster's resource configuration.
            return Err(LlmError::invalid_request(
                "Service Fabric managed identity does not take a client id (with_managed_identity_client_id or AZURE_CLIENT_ID); the identity is set by the cluster's configuration (https://aka.ms/servicefabricmi)",
            ));
        }
        {
            let mut query = url.query_pairs_mut();
            query
                .append_pair("api-version", api_version)
                .append_pair("resource", &resource);
            if let Some(id) = &client_id {
                query.append_pair("client_id", id);
            }
        }
        let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
        let loopback = matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1" | "[::1]");
        let policy = match host.as_str() {
            // The link-local instance metadata address Azure shares with other clouds.
            "169.254.169.254" => TrustedHostPolicy::aws_imds_only(),
            _ if loopback => TrustedHostPolicy::localhost_only(),
            _ => {
                let policy = TrustedHostPolicy::for_base_url(url.as_str())?;
                if url.scheme() != "https" {
                    return Err(LlmError::invalid_request(format!(
                        "managed identity endpoint `{host}` must be loopback, 169.254.169.254 or https"
                    )));
                }
                policy
            }
        };

        let is_arc = matches!(source, ManagedIdentitySource::Arc { .. });
        let resp = match source {
            ManagedIdentitySource::ServiceFabric {
                secret, thumbprint, ..
            } => {
                if url.scheme() != "https" {
                    return Err(LlmError::invalid_request(
                        "the Service Fabric managed identity endpoint must use https",
                    ));
                }
                credential_request(
                    &thumbprint_pinned_transport(thumbprint)?,
                    policy,
                    "azure-managed-identity",
                    url.as_str(),
                    Method::GET,
                    &[("Secret".to_string(), secret.expose_secret().to_string())],
                    None,
                )
                .await?
            }
            ManagedIdentitySource::AppService { header, .. } => {
                credential_request(
                    &metadata_transport()?,
                    policy,
                    "azure-managed-identity",
                    url.as_str(),
                    Method::GET,
                    &[(
                        "X-IDENTITY-HEADER".to_string(),
                        header.expose_secret().to_string(),
                    )],
                    None,
                )
                .await?
            }
            ManagedIdentitySource::Arc { .. } => {
                if !loopback {
                    return Err(LlmError::invalid_request(format!(
                        "the Azure Arc managed identity endpoint must be loopback, not `{host}`"
                    )));
                }
                self.arc_token_response(url.as_str(), policy, env).await?
            }
            ManagedIdentitySource::Imds { .. } => {
                credential_request(
                    &metadata_transport()?,
                    policy,
                    "azure-managed-identity",
                    url.as_str(),
                    Method::GET,
                    &[("Metadata".to_string(), "true".to_string())],
                    None,
                )
                .await?
            }
        };
        let token = parse_oauth_access_token(&resp)?;
        if is_arc && let Some(id) = client_id.as_deref() {
            confirm_arc_identity(&resp, id)?;
        }
        Ok(token)
    }

    /// The Azure Arc token response: the first request is answered with `401` and
    /// `WWW-Authenticate: Basic realm=<key file>`; the key file's content, read after the
    /// checks Microsoft documents, authenticates the second request as `Authorization: Basic`.
    async fn arc_token_response(
        &self,
        url: &str,
        policy: TrustedHostPolicy,
        env: Env<'_>,
    ) -> Result<bytes::Bytes, LlmError> {
        let transport = metadata_transport()?;
        let signer = crate::auth::NoAuthSigner::with_policy(policy.clone());
        let ctx = connectllm_core::CallContext::pinned("azure-managed-identity", "credentials");
        let metadata = ("Metadata".to_string(), "true".to_string());
        let (status, headers, body) = crate::accounting::detached(transport.send_unchecked(
            &ctx,
            &signer,
            "azure-managed-identity",
            url,
            Method::GET,
            std::slice::from_ref(&metadata),
        ))
        .await?;
        if status != http::StatusCode::UNAUTHORIZED {
            if !status.is_success() {
                return Err(crate::transport::classify_http_error(
                    status,
                    &headers,
                    &body,
                    "azure-managed-identity",
                    None,
                ));
            }
            return Err(LlmError::auth_expired(format!(
                "Azure Arc managed identity answered {status} instead of the expected 401 challenge"
            )));
        }
        let challenge = headers
            .get(http::header::WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| {
                LlmError::auth_expired(
                    "Azure Arc managed identity sent no WWW-Authenticate challenge",
                )
            })?;
        let key = self.arc_key(challenge, env).await?;
        credential_request(
            &transport,
            policy,
            "azure-managed-identity",
            url,
            Method::GET,
            &[
                metadata,
                (
                    "Authorization".to_string(),
                    format!("Basic {}", key.expose_secret()),
                ),
            ],
            None,
        )
        .await
    }

    /// The directory the Azure Arc agent writes its key files to:
    /// `/var/opt/azcmagent/tokens` on Linux, `%ProgramData%\AzureConnectedMachineAgent\Tokens`
    /// on Windows. Arc managed identity is not available on other platforms.
    fn arc_key_dir(&self, env: Env<'_>) -> Result<PathBuf, LlmError> {
        if let Some(dir) = &self.arc_key_dir {
            return Ok(dir.clone());
        }
        if cfg!(target_os = "linux") {
            Ok(PathBuf::from("/var/opt/azcmagent/tokens"))
        } else if cfg!(windows) {
            let program_data = env("ProgramData")
                .or_else(|| env("PROGRAMDATA"))
                .and_then(non_blank)
                .ok_or_else(|| {
                    LlmError::auth_expired(
                        "ProgramData is not set, so the Azure Arc key file directory is unknown",
                    )
                })?;
            Ok(PathBuf::from(program_data)
                .join("AzureConnectedMachineAgent")
                .join("Tokens"))
        } else {
            Err(LlmError::auth_expired(
                "Azure Arc managed identity is supported only on Linux and Windows",
            ))
        }
    }

    /// Reads the key file a `Basic realm=<path>` challenge names, after checking, as the Azure
    /// SDKs do, that it is a `.key` file directly in the agent's key directory (symbolic links
    /// resolved) and at most 4096 bytes.
    async fn arc_key(&self, challenge: &str, env: Env<'_>) -> Result<SecretString, LlmError> {
        let refused = |why: &str| {
            LlmError::auth_expired(format!(
                "refused the Azure Arc key file challenge `{challenge}`: {why}"
            ))
        };
        let (scheme, path) = challenge
            .split_once('=')
            .ok_or_else(|| refused("expected `Basic realm=<path>`"))?;
        if !scheme.trim().eq_ignore_ascii_case("basic realm") {
            return Err(refused("expected `Basic realm=<path>`"));
        }
        let path = std::path::Path::new(path.trim());
        let dir = self.arc_key_dir(env)?;
        if path.parent() != Some(dir.as_path())
            || path.extension().and_then(|e| e.to_str()) != Some("key")
        {
            return Err(refused(&format!(
                "the key file must be a `.key` file in `{}`",
                dir.display()
            )));
        }
        let (real_path, real_dir) = match (
            tokio::fs::canonicalize(path).await,
            tokio::fs::canonicalize(&dir).await,
        ) {
            (Ok(p), Ok(d)) => (p, d),
            (Err(err), _) | (_, Err(err)) => return Err(refused(&err.to_string())),
        };
        if real_path.parent() != Some(real_dir.as_path()) {
            return Err(refused("the key file resolves outside the key directory"));
        }
        let mut file = tokio::fs::File::open(&real_path)
            .await
            .map_err(|err| refused(&err.to_string()))?;
        let meta = file
            .metadata()
            .await
            .map_err(|err| refused(&err.to_string()))?;
        if !meta.is_file() || meta.len() > ARC_KEY_FILE_MAX_BYTES {
            return Err(refused("the key file is not a file of at most 4096 bytes"));
        }
        let mut key = zeroize::Zeroizing::new(String::new());
        tokio::io::AsyncReadExt::read_to_string(&mut file, &mut key)
            .await
            .map_err(|err| refused(&err.to_string()))?;
        if key.len() as u64 > ARC_KEY_FILE_MAX_BYTES || key.is_empty() {
            return Err(refused("the key file is empty or larger than 4096 bytes"));
        }
        Ok(SecretString::from(key.as_str()))
    }

    pub(crate) async fn fetch_with_env(
        &self,
        force_refresh: bool,
        env: Env<'_>,
    ) -> Result<AccessToken, LlmError> {
        if !force_refresh && let Some(tok) = env("AZURE_ACCESS_TOKEN").and_then(non_blank) {
            return Ok(AccessToken::new(tok));
        }
        match &self.credential {
            Credential::ClientSecret { tenant_id, .. } => {
                self.client_credentials(tenant_id, None).await
            }
            Credential::WorkloadIdentity {
                tenant_id,
                token_file,
                ..
            } => {
                let assertion = tokio::fs::read_to_string(token_file).await.map_err(|err| {
                    LlmError::auth_expired(format!(
                        "cannot read Azure federated token file `{}`: {err}",
                        token_file.display()
                    ))
                })?;
                let assertion = assertion.trim();
                if assertion.is_empty() {
                    return Err(LlmError::auth_expired(format!(
                        "Azure federated token file `{}` is empty",
                        token_file.display()
                    )));
                }
                self.client_credentials(tenant_id, Some(SecretString::from(assertion.to_string())))
                    .await
            }
            Credential::ManagedIdentity {
                client_id,
                imds_url,
            } => {
                self.managed_identity_token(client_id.as_deref(), imds_url, env)
                    .await
            }
        }
    }
}

impl TokenSource for AzureEntraTokenSource {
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
