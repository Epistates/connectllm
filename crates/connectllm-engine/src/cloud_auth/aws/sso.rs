//! AWS IAM Identity Center (SSO) credentials and the SSO token cache.

use super::config::{AwsConfigFile, AwsProfileConfig, aws_sso_cache_key};
use super::{AwsCredentials, DefaultAwsCredentials, aws_regional_endpoint};
use crate::auth::NoAuthSigner;
use crate::time::{format_rfc3339_utc, parse_rfc3339_epoch_secs};
use crate::transport::HttpTransport;
use connectllm_core::{CallContext, LlmError, SecretString};
use http::Method;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::io::AsyncWriteExt;

impl DefaultAwsCredentials {
    pub(super) async fn resolve_sso_credentials(
        &self,
        profile: &str,
        p: &AwsProfileConfig,
        config_file: Option<&AwsConfigFile>,
    ) -> Result<(AwsCredentials, Option<u64>), LlmError> {
        let session_cfg = p
            .sso_session
            .as_deref()
            .and_then(|name| config_file.and_then(|c| c.sso_sessions.get(name)));

        let start_url = p
            .sso_start_url
            .as_deref()
            .or_else(|| session_cfg.map(|s| s.start_url.as_str()))
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                LlmError::auth_expired(format!("AWS SSO profile `{profile}` missing sso_start_url"))
            })?;
        let sso_region = p
            .sso_region
            .as_deref()
            .or_else(|| session_cfg.map(|s| s.region.as_str()))
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                LlmError::auth_expired(format!("AWS SSO profile `{profile}` missing sso_region"))
            })?;
        let account_id = p
            .sso_account_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                LlmError::auth_expired(format!(
                    "AWS SSO profile `{profile}` missing sso_account_id"
                ))
            })?;
        let role_name = p
            .sso_role_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                LlmError::auth_expired(format!("AWS SSO profile `{profile}` missing sso_role_name"))
            })?;

        let cache_dir = self.resolve_sso_cache_dir().ok_or_else(|| LlmError::auth_expired(format!(
            "cannot locate ~/.aws/sso/cache for AWS SSO profile `{profile}`; run `aws sso login --profile {profile}`"
        )))?;

        let cache_key = aws_sso_cache_key(p.sso_session.as_deref(), start_url);
        let primary_path = cache_dir.join(format!("{cache_key}.json"));
        let (cache_path, mut token_val) = match tokio::fs::read(&primary_path).await {
            Ok(bytes) => {
                let parsed: Value = serde_json::from_slice(&bytes).map_err(|err| {
                    LlmError::auth_expired(format!("invalid AWS SSO cache JSON `{}`: {err}", primary_path.display()))
                })?;
                (primary_path, parsed)
            }
            Err(_) => {
                find_sso_cache_by_start_url(&cache_dir, start_url)
                    .await
                    .ok_or_else(|| LlmError::auth_expired(format!(
                        "AWS SSO cached token not found for profile `{profile}`; run `aws sso login --profile {profile}`"
                    )))?
            }
        };

        let now = Self::now_epoch_secs();
        let expires_at = token_val
            .get("expiresAt")
            .and_then(Value::as_str)
            .and_then(parse_rfc3339_epoch_secs)
            .unwrap_or(0);

        let access_token = if now.saturating_add(60) >= expires_at {
            let refresh_tok = token_val
                .get("refreshToken")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string);
            let client_id = token_val
                .get("clientId")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string);
            let client_secret = token_val
                .get("clientSecret")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string);

            if let (Some(rt), Some(cid), Some(csec)) = (refresh_tok, client_id, client_secret) {
                self.refresh_sso_oidc_token(
                    sso_region,
                    &cache_path,
                    &mut token_val,
                    &cid,
                    &csec,
                    &rt,
                )
                .await?
            } else {
                return Err(LlmError::auth_expired(format!(
                    "AWS SSO session expired for profile `{profile}`; run `aws sso login --profile {profile}`"
                )));
            }
        } else {
            token_val
                .get("accessToken")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| LlmError::auth_expired(format!(
                    "AWS SSO cache missing accessToken for profile `{profile}`; run `aws sso login --profile {profile}`"
                )))?
                .to_string()
        };

        let (portal_base, policy) = aws_regional_endpoint(
            self.sso_portal_base_url.as_deref(),
            "portal.sso",
            sso_region,
            "aws-sso-portal",
        )?;
        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("account_id", account_id)
            .append_pair("role_name", role_name)
            .finish();
        let url = format!(
            "{}/federation/credentials?{query}",
            portal_base.trim_end_matches('/')
        );
        let signer = NoAuthSigner::with_policy(policy);
        let ctx = CallContext::pinned("aws-sso", "sso");
        let transport = self.ensure_transport()?;
        let headers = vec![("x-amz-sso_bearer_token".to_string(), access_token)];

        let (_, _, resp_bytes) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-sso",
                None,
                &url,
                Method::GET,
                &headers,
                None,
            )
            .await?;

        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct SsoRoleCredentials {
            access_key_id: String,
            secret_access_key: String,
            session_token: String,
            #[serde(default)]
            expiration: Option<u64>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct SsoPortalResp {
            role_credentials: SsoRoleCredentials,
        }

        let parsed: SsoPortalResp = serde_json::from_slice(&resp_bytes).map_err(|err| {
            LlmError::auth_expired(format!("invalid AWS SSO portal credentials JSON: {err}"))
        })?;
        let rc = parsed.role_credentials;
        if rc.access_key_id.trim().is_empty() || rc.secret_access_key.trim().is_empty() {
            return Err(LlmError::auth_expired(
                "AWS SSO portal returned empty roleCredentials",
            ));
        }
        Ok((
            AwsCredentials {
                access_key_id: rc.access_key_id,
                secret_access_key: SecretString::from(rc.secret_access_key),
                session_token: Some(SecretString::from(rc.session_token))
                    .filter(|s| !s.expose_secret().trim().is_empty()),
            },
            rc.expiration.map(|ms| ms / 1000),
        ))
    }

    async fn refresh_sso_oidc_token(
        &self,
        sso_region: &str,
        cache_path: &Path,
        token_val: &mut Value,
        client_id: &str,
        client_secret: &str,
        refresh_token: &str,
    ) -> Result<String, LlmError> {
        let (oidc_base, policy) = aws_regional_endpoint(
            self.sso_oidc_base_url.as_deref(),
            "oidc",
            sso_region,
            "aws-sso-oidc",
        )?;
        let url = HttpTransport::join_endpoint_url(&oidc_base, "/token")?;
        let signer = NoAuthSigner::with_policy(policy);
        let ctx = CallContext::pinned("aws-sso-oidc", "sso");
        let transport = self.ensure_transport()?;

        let body = serde_json::to_vec(&json!({
            "clientId": client_id,
            "clientSecret": client_secret,
            "grantType": "refresh_token",
            "refreshToken": refresh_token,
        }))
        .unwrap_or_default();

        let (_, _, resp_bytes) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-sso-oidc",
                None,
                &url,
                Method::POST,
                &[],
                Some(body),
            )
            .await?;

        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct OidcTokenResp {
            access_token: String,
            expires_in: u64,
            #[serde(default)]
            refresh_token: Option<String>,
        }
        let refreshed: OidcTokenResp = serde_json::from_slice(&resp_bytes).map_err(|err| {
            LlmError::auth_expired(format!("invalid AWS SSO OIDC refresh JSON: {err}"))
        })?;
        if refreshed.access_token.trim().is_empty() {
            return Err(LlmError::auth_expired(
                "AWS SSO OIDC refresh returned empty accessToken",
            ));
        }

        let new_expires_at =
            format_rfc3339_utc(Self::now_epoch_secs().saturating_add(refreshed.expires_in));
        if let Some(obj) = token_val.as_object_mut() {
            obj.insert(
                "accessToken".into(),
                Value::String(refreshed.access_token.clone()),
            );
            obj.insert("expiresAt".into(), Value::String(new_expires_at));
            if let Some(new_rt) = refreshed.refresh_token {
                obj.insert("refreshToken".into(), Value::String(new_rt));
            }
        }
        let _ = write_json_file_atomic_private(cache_path, token_val).await;
        Ok(refreshed.access_token)
    }
}

async fn find_sso_cache_by_start_url(
    cache_dir: &Path,
    start_url: &str,
) -> Option<(PathBuf, Value)> {
    let target = start_url.trim().trim_end_matches('/');
    let mut entries = tokio::fs::read_dir(cache_dir).await.ok()?;
    let mut best: Option<(u64, PathBuf, Value)> = None;
    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = tokio::fs::read(&path).await else {
            continue;
        };
        let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let Some(su) = val.get("startUrl").and_then(Value::as_str) else {
            continue;
        };
        if su.trim().trim_end_matches('/') == target {
            let exp = val
                .get("expiresAt")
                .and_then(Value::as_str)
                .and_then(parse_rfc3339_epoch_secs)
                .unwrap_or(0);
            if best.as_ref().is_none_or(|(b_exp, _, _)| exp > *b_exp) {
                best = Some((exp, path, val));
            }
        }
    }
    best.map(|(_, path, val)| (path, val))
}

async fn write_json_file_atomic_private(path: &Path, val: &Value) -> Result<(), LlmError> {
    static SSO_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SSO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".{}.tmp.{seq}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("sso")
    ));
    let bytes = serde_json::to_vec_pretty(val)
        .map_err(|err| LlmError::transient(format!("failed serializing SSO cache JSON: {err}")))?;
    // The temp file is created owner-only (0600 on unix) so the token is never readable by
    // others, not even between creation and rename.
    let written = async {
        let mut options = tokio::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(&tmp).await?;
        file.write_all(&bytes).await?;
        file.sync_all().await
    }
    .await;
    if let Err(err) = written {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(LlmError::transient(format!(
            "failed writing SSO cache temp file: {err}"
        )));
    }
    tokio::fs::rename(&tmp, path)
        .await
        .map_err(|err| LlmError::transient(format!("failed replacing SSO cache file: {err}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(unix)]
    #[tokio::test]
    async fn sso_cache_is_written_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "connectllm_sso_mode_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.json");
        write_json_file_atomic_private(&path, &json!({"accessToken": "t"}))
            .await
            .unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
