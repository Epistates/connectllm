//! AWS credentials, the providers that supply them, and the default provider chain.

use super::config::{
    AwsConfigFile, AwsProfileConfig, parse_aws_config_ini, parse_aws_credentials_ini,
};
use super::process::run_credential_process;
use crate::auth::refresh_after;
use crate::transport::{HttpTransport, TransportConfig};
use connectllm_core::{BoxFuture, LlmError, SecretString};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, RwLock};

/// One set of AWS credentials for SigV4 signing.
///
/// The secret key and session token are `SecretString`s, so `Debug` output redacts them; the
/// access key ID is not secret and is shown.
#[derive(Clone, Debug)]
pub struct AwsCredentials {
    /// The access key ID (`AKIA...` for long-term keys, `ASIA...` for temporary ones).
    pub access_key_id: String,
    /// The secret access key.
    pub secret_access_key: SecretString,
    /// The session token that temporary (STS, SSO, container, IMDS) credentials carry.
    pub session_token: Option<SecretString>,
}

/// A source of AWS credentials for an `AwsSigV4Signer`.
pub trait AwsCredentialsProvider: Send + Sync {
    /// Returns the current credentials.
    ///
    /// The signer passes `refresh = true` after a request failed with expired or rejected
    /// credentials; providers that cache should then fetch fresh ones instead of returning the
    /// cached set. Failures are reported as `LlmError::AuthExpired` or
    /// `LlmError::InvalidRequest` (for configuration errors).
    fn credentials<'a>(&'a self, refresh: bool) -> BoxFuture<'a, Result<AwsCredentials, LlmError>>;
}

/// A provider that always returns the same credentials and ignores refresh requests.
#[derive(Clone, Debug)]
pub struct StaticAwsCredentials(pub AwsCredentials);

impl AwsCredentialsProvider for StaticAwsCredentials {
    fn credentials<'a>(
        &'a self,
        _refresh: bool,
    ) -> BoxFuture<'a, Result<AwsCredentials, LlmError>> {
        Box::pin(async move { Ok(self.0.clone()) })
    }
}

/// A provider that reads `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and, when set and not
/// blank, `AWS_SESSION_TOKEN` on every call.
///
/// Fails with `LlmError::AuthExpired` when either of the first two is unset.
#[derive(Clone, Debug, Default)]
pub struct EnvAwsCredentials;

impl AwsCredentialsProvider for EnvAwsCredentials {
    fn credentials<'a>(
        &'a self,
        _refresh: bool,
    ) -> BoxFuture<'a, Result<AwsCredentials, LlmError>> {
        Box::pin(async {
            let access_key_id = std::env::var("AWS_ACCESS_KEY_ID")
                .map_err(|_| LlmError::auth_expired("AWS_ACCESS_KEY_ID is not set"))?;
            let secret = std::env::var("AWS_SECRET_ACCESS_KEY")
                .map_err(|_| LlmError::auth_expired("AWS_SECRET_ACCESS_KEY is not set"))?;
            let session_token = std::env::var("AWS_SESSION_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(SecretString::from);
            Ok(AwsCredentials {
                access_key_id,
                secret_access_key: SecretString::from(secret),
                session_token,
            })
        })
    }
}

pub(super) type AwsCredsWithExpiry = (AwsCredentials, Option<u64>);

#[derive(Clone)]
pub(super) struct CachedAwsCredentials {
    creds: AwsCredentials,
    /// When to fetch again: about five minutes before expiry, with jitter (see
    /// [`refresh_after`]).
    refresh_at_epoch_secs: Option<u64>,
    fetched_at: Instant,
}

impl CachedAwsCredentials {
    fn new(creds: AwsCredentials, expires_at_epoch_secs: Option<u64>, now_secs: u64) -> Self {
        let refresh_at_epoch_secs = expires_at_epoch_secs.map(|exp| {
            let lifetime = Duration::from_secs(exp.saturating_sub(now_secs));
            now_secs.saturating_add(refresh_after(lifetime).as_secs())
        });
        Self {
            creds,
            refresh_at_epoch_secs,
            fetched_at: Instant::now(),
        }
    }

    fn is_expired(&self, now_secs: u64) -> bool {
        match self.refresh_at_epoch_secs {
            Some(at) => now_secs >= at,
            None => self.fetched_at.elapsed() >= Duration::from_secs(300),
        }
    }
}

/// The AWS credential chain, with expiry-aware caching and concurrent refresh deduplication.
///
/// Sources are tried in this order; the first that yields credentials wins:
/// 1. Environment variables (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`).
/// 2. Web identity token (`AWS_WEB_IDENTITY_TOKEN_FILE` + `AWS_ROLE_ARN`).
/// 3. `~/.aws/credentials` and `~/.aws/config` profiles (static keys, STS `AssumeRole` chaining,
///    `AssumeRoleWithWebIdentity`, AWS SSO / IAM Identity Center with OIDC token refresh,
///    opt-in `credential_process`).
/// 4. ECS / EKS Pod Identity container credentials.
/// 5. Opt-in EC2 IMDSv2 (`http://169.254.169.254`).
///
/// Steps 1, 2 and 4 read the environment and are skipped when [`with_env`](Self::with_env) is
/// `false`. Credentials with an expiry are refreshed about five minutes before it (with up to a
/// minute of jitter, and never past half of a short lifetime); credentials without one are
/// reused for 5 minutes. Concurrent callers share one fetch, and callers with a still-valid cached entry
/// are never blocked by a refresh in flight.
///
/// Each STS, SSO and OIDC request is pinned to exactly `https://{service}.{region}.amazonaws.com`
/// unless a base-URL override is set. Metadata endpoints (IMDS and container credentials) are
/// reached without any HTTP proxy, so the credentials they return never pass through one.
#[derive(Clone)]
pub struct DefaultAwsCredentials {
    pub(super) transport: Option<HttpTransport>,
    pub(super) profile: Option<String>,
    pub(super) credentials_path: Option<PathBuf>,
    pub(super) config_path: Option<PathBuf>,
    pub(super) sso_cache_dir: Option<PathBuf>,
    pub(super) region: Option<String>,
    pub(super) use_env: bool,
    pub(super) use_imds: bool,
    pub(super) use_credential_process: bool,
    pub(super) use_container_credentials: bool,
    pub(super) imds_base_url: String,
    pub(super) sts_base_url: Option<String>,
    pub(super) sso_portal_base_url: Option<String>,
    pub(super) sso_oidc_base_url: Option<String>,
    pub(super) cache: Arc<RwLock<Option<CachedAwsCredentials>>>,
    /// Serializes refreshes. The cache lock is never held across the network, so readers of a
    /// still-valid entry are not blocked by a refresh in flight.
    pub(super) refresh_gate: Arc<Mutex<()>>,
}

impl Default for DefaultAwsCredentials {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultAwsCredentials {
    /// The default chain: environment and container credentials on, the `default` profile
    /// (or `AWS_PROFILE`), and IMDS and `credential_process` off unless
    /// `CONNECTLLM_AWS_IMDS` or `CONNECTLLM_AWS_CREDENTIAL_PROCESS` is `1` or `true`.
    pub fn new() -> Self {
        let env_imds = std::env::var("CONNECTLLM_AWS_IMDS")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
            .unwrap_or(false);
        let env_proc = std::env::var("CONNECTLLM_AWS_CREDENTIAL_PROCESS")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
            .unwrap_or(false);
        Self {
            transport: None,
            profile: None,
            credentials_path: None,
            config_path: None,
            sso_cache_dir: None,
            region: None,
            use_env: true,
            use_imds: env_imds,
            use_credential_process: env_proc,
            use_container_credentials: true,
            imds_base_url: "http://169.254.169.254".to_string(),
            sts_base_url: None,
            sso_portal_base_url: None,
            sso_oidc_base_url: None,
            cache: Arc::new(RwLock::new(None)),
            refresh_gate: Arc::new(Mutex::new(())),
        }
    }

    /// Sets the transport for STS, SSO and OIDC requests (default: a new transport with the
    /// default configuration). Metadata endpoints always use their own proxy-free transport.
    pub fn with_transport(mut self, transport: HttpTransport) -> Self {
        self.transport = Some(transport);
        self
    }

    /// Uses the named profile instead of `AWS_PROFILE` or `default`.
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }

    /// Reads static credentials from `path` instead of `AWS_SHARED_CREDENTIALS_FILE` or
    /// `~/.aws/credentials`.
    pub fn with_credentials_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.credentials_path = Some(path.into());
        self
    }

    /// Reads profiles from `path` instead of `AWS_CONFIG_FILE` or `~/.aws/config`.
    pub fn with_config_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config_path = Some(path.into());
        self
    }

    /// Reads and writes cached SSO tokens in `path` instead of `~/.aws/sso/cache`.
    pub fn with_sso_cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.sso_cache_dir = Some(path.into());
        self
    }

    /// Sets the region for STS calls, overriding the profile's `region`, `AWS_REGION` and
    /// `AWS_DEFAULT_REGION` (the fallback is `us-east-1`).
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// Turns reading the environment on or off (default on).
    ///
    /// When off, the chain ignores `AWS_*` credential, web identity, profile, file path, region
    /// and container-credential variables, which isolates it from the process environment.
    pub fn with_env(mut self, enabled: bool) -> Self {
        self.use_env = enabled;
        self
    }

    /// Turns the EC2 instance metadata (IMDSv2) source on or off (default off unless
    /// `CONNECTLLM_AWS_IMDS` is set).
    pub fn with_imds(mut self, enabled: bool) -> Self {
        self.use_imds = enabled;
        self
    }

    /// Replaces the IMDS base URL (default `http://169.254.169.254`), for tests.
    ///
    /// Any host other than `169.254.169.254` is only allowed when it is a loopback address.
    pub fn with_imds_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.imds_base_url = base_url.into();
        self
    }

    /// Allows profiles to run their `credential_process` command (default off unless
    /// `CONNECTLLM_AWS_CREDENTIAL_PROCESS` is set).
    ///
    /// The command runs as a child process with this process's privileges. While this is off,
    /// a profile that relies on `credential_process` fails with `LlmError::AuthExpired`.
    pub fn with_credential_process(mut self, enabled: bool) -> Self {
        self.use_credential_process = enabled;
        self
    }

    /// Turns the ECS / EKS Pod Identity container credential source on or off (default on).
    pub fn with_container_credentials(mut self, enabled: bool) -> Self {
        self.use_container_credentials = enabled;
        self
    }

    /// Replaces the STS base URL; the override is trusted as given and its host becomes the
    /// only one allowed for STS requests.
    pub fn with_sts_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.sts_base_url = Some(base_url.into());
        self
    }

    /// Replaces the IAM Identity Center portal base URL; the override is trusted as given and
    /// its host becomes the only one allowed for portal requests.
    pub fn with_sso_portal_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.sso_portal_base_url = Some(base_url.into());
        self
    }

    /// Replaces the IAM Identity Center OIDC base URL; the override is trusted as given and its
    /// host becomes the only one allowed for token refresh requests.
    pub fn with_sso_oidc_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.sso_oidc_base_url = Some(base_url.into());
        self
    }

    pub(super) fn resolve_profile(&self) -> String {
        if let Some(p) = &self.profile {
            return p.clone();
        }
        if self.use_env
            && let Ok(p) = std::env::var("AWS_PROFILE")
            && !p.trim().is_empty()
        {
            return p;
        }
        "default".to_string()
    }

    pub(super) fn resolve_credentials_path(&self) -> Option<PathBuf> {
        if let Some(p) = &self.credentials_path {
            return Some(p.clone());
        }
        if self.use_env
            && let Ok(env_path) = std::env::var("AWS_SHARED_CREDENTIALS_FILE")
            && !env_path.trim().is_empty()
        {
            return Some(PathBuf::from(env_path));
        }
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".aws/credentials"))
    }

    pub(super) fn resolve_config_path(&self) -> Option<PathBuf> {
        if let Some(p) = &self.config_path {
            return Some(p.clone());
        }
        if self.use_env
            && let Ok(env_path) = std::env::var("AWS_CONFIG_FILE")
            && !env_path.trim().is_empty()
        {
            return Some(PathBuf::from(env_path));
        }
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".aws/config"))
    }

    pub(super) fn resolve_sso_cache_dir(&self) -> Option<PathBuf> {
        if let Some(d) = &self.sso_cache_dir {
            return Some(d.clone());
        }
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".aws/sso/cache"))
    }

    pub(super) fn ensure_transport(&self) -> Result<HttpTransport, LlmError> {
        if let Some(t) = &self.transport {
            return Ok(t.clone());
        }
        HttpTransport::new(TransportConfig::default())
    }

    pub(super) fn now_epoch_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    pub(super) fn effective_sts_region(&self, profile_cfg: Option<&AwsProfileConfig>) -> String {
        if let Some(r) = &self.region {
            return r.clone();
        }
        if let Some(r) = profile_cfg.and_then(|p| p.region.clone()) {
            return r;
        }
        if self.use_env
            && let Ok(r) =
                std::env::var("AWS_REGION").or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
            && !r.trim().is_empty()
        {
            return r;
        }
        "us-east-1".to_string()
    }

    async fn resolve_root(&self) -> Result<(AwsCredentials, Option<u64>), LlmError> {
        if self.use_env {
            if let Ok(creds) = EnvAwsCredentials.credentials(false).await {
                return Ok((creds, None));
            }
            if let (Ok(tok_file), Ok(role_arn)) = (
                std::env::var("AWS_WEB_IDENTITY_TOKEN_FILE"),
                std::env::var("AWS_ROLE_ARN"),
            ) && !tok_file.trim().is_empty()
                && !role_arn.trim().is_empty()
            {
                let sess_name = std::env::var("AWS_ROLE_SESSION_NAME")
                    .ok()
                    .filter(|s| !s.trim().is_empty());
                let sts_region = self.effective_sts_region(None);
                return self
                    .assume_role_with_web_identity(
                        &sts_region,
                        &role_arn,
                        &tok_file,
                        sess_name.as_deref(),
                    )
                    .await;
            }
        }

        let creds_text = match self.resolve_credentials_path() {
            Some(path) => tokio::fs::read_to_string(&path).await.ok(),
            None => None,
        };
        let config_file = match self.resolve_config_path() {
            Some(path) => tokio::fs::read_to_string(&path)
                .await
                .ok()
                .map(|txt| parse_aws_config_ini(&txt)),
            None => None,
        };

        let profile = self.resolve_profile();
        let mut visited = HashSet::new();
        if let Some(res) = self
            .resolve_profile_chain(
                &profile,
                creds_text.as_deref(),
                config_file.as_ref(),
                &mut visited,
                0,
            )
            .await?
        {
            return Ok(res);
        }

        if self.use_container_credentials
            && self.use_env
            && let Some(res) = self.fetch_container_credentials().await?
        {
            return Ok(res);
        }

        if self.use_imds {
            return self.fetch_imds_credentials().await;
        }

        Err(LlmError::auth_expired(format!(
            "no AWS credentials found for profile `{profile}` in env vars, ~/.aws/credentials, ~/.aws/config (SSO/STS), container credentials, or IMDSv2"
        )))
    }

    fn resolve_profile_chain<'a>(
        &'a self,
        profile: &'a str,
        creds_text: Option<&'a str>,
        config_file: Option<&'a AwsConfigFile>,
        visited: &'a mut HashSet<String>,
        depth: usize,
    ) -> BoxFuture<'a, Result<Option<AwsCredsWithExpiry>, LlmError>> {
        Box::pin(async move {
            if depth >= 8 || !visited.insert(profile.to_string()) {
                return Err(LlmError::invalid_request(format!(
                    "circular or too-deep AWS source_profile reference at `{profile}`"
                )));
            }

            let prof_cfg = config_file.and_then(|c| c.profiles.get(profile));

            // 1. Static credentials in ~/.aws/credentials or ~/.aws/config
            if let Some(text) = creds_text
                && let Some(creds) = parse_aws_credentials_ini(text, profile)
            {
                return Ok(Some((creds, None)));
            }
            if let Some(p) = prof_cfg
                && let (Some(ak), Some(sk)) = (&p.aws_access_key_id, &p.aws_secret_access_key)
            {
                return Ok(Some((
                    AwsCredentials {
                        access_key_id: ak.clone(),
                        secret_access_key: SecretString::from(sk.clone()),
                        session_token: p.aws_session_token.as_deref().map(SecretString::from),
                    },
                    None,
                )));
            }

            let Some(p) = prof_cfg else {
                return Ok(None);
            };

            // 2. STS AssumeRole / WebIdentity
            if let Some(role_arn) = &p.role_arn {
                let sts_region = self.effective_sts_region(Some(p));
                if let Some(tok_file) = &p.web_identity_token_file {
                    let res = self
                        .assume_role_with_web_identity(
                            &sts_region,
                            role_arn,
                            tok_file,
                            p.role_session_name.as_deref(),
                        )
                        .await?;
                    return Ok(Some(res));
                }

                let source_creds = if let Some(src_prof) = &p.source_profile {
                    self.resolve_profile_chain(
                        src_prof,
                        creds_text,
                        config_file,
                        visited,
                        depth + 1,
                    )
                    .await?
                    .map(|(c, _)| c)
                    .ok_or_else(|| LlmError::auth_expired(format!(
                        "AWS source_profile `{src_prof}` for profile `{profile}` produced no credentials"
                    )))?
                } else if let Some(src) = &p.credential_source {
                    match src.as_str() {
                        "Environment" => EnvAwsCredentials.credentials(false).await?,
                        "Ec2InstanceMetadata" => self.fetch_imds_credentials().await?.0,
                        "EcsContainer" => self
                            .fetch_container_credentials()
                            .await?
                            .map(|(c, _)| c)
                            .ok_or_else(|| LlmError::auth_expired("credential_source=EcsContainer selected but no ECS container URI env var is set"))?,
                        other => {
                            return Err(LlmError::invalid_request(format!("unsupported AWS credential_source `{other}`")));
                        }
                    }
                } else {
                    return Err(LlmError::auth_expired(format!(
                        "AWS profile `{profile}` sets role_arn without source_profile, credential_source, or web_identity_token_file"
                    )));
                };

                let res = self
                    .assume_role(
                        &sts_region,
                        source_creds,
                        role_arn,
                        p.role_session_name.as_deref(),
                        p.external_id.as_deref(),
                    )
                    .await?;
                return Ok(Some(res));
            }

            // 3. AWS SSO / IAM Identity Center
            if p.sso_session.is_some() || p.sso_start_url.is_some() {
                let res = self
                    .resolve_sso_credentials(profile, p, config_file)
                    .await?;
                return Ok(Some(res));
            }

            // 4. Opt-in external credential_process
            if let Some(cmd) = &p.credential_process {
                if !self.use_credential_process {
                    return Err(LlmError::auth_expired(format!(
                        "AWS profile `{profile}` uses credential_process which is disabled by default; enable via .with_credential_process(true), aws_allow_credential_process = true, or CONNECTLLM_AWS_CREDENTIAL_PROCESS=1"
                    )));
                }
                let res = run_credential_process(cmd).await?;
                return Ok(Some(res));
            }

            Ok(None)
        })
    }
}

impl AwsCredentialsProvider for DefaultAwsCredentials {
    fn credentials<'a>(&'a self, refresh: bool) -> BoxFuture<'a, Result<AwsCredentials, LlmError>> {
        Box::pin(async move {
            let started_at = Instant::now();
            let now = Self::now_epoch_secs();
            if !refresh {
                let guard = self.cache.read().await;
                if let Some(entry) = guard.as_ref().filter(|c| !c.is_expired(now)) {
                    return Ok(entry.creds.clone());
                }
            }

            // One refresh at a time; callers that waited reuse what the winner fetched.
            let _refreshing = self.refresh_gate.lock().await;
            {
                let guard = self.cache.read().await;
                let now = Self::now_epoch_secs();
                if let Some(existing) = guard.as_ref().filter(|existing| {
                    if refresh {
                        existing.fetched_at > started_at && !existing.is_expired(now)
                    } else {
                        !existing.is_expired(now)
                    }
                }) {
                    return Ok(existing.creds.clone());
                }
            }

            let (creds, expires_at_epoch_secs) = self.resolve_root().await?;
            *self.cache.write().await = Some(CachedAwsCredentials::new(
                creds.clone(),
                expires_at_epoch_secs,
                Self::now_epoch_secs(),
            ));
            Ok(creds)
        })
    }
}
