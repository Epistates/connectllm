//! The shared AWS config and credentials files (`~/.aws/config`, `~/.aws/credentials`).

use super::AwsCredentials;
use crate::cloud_auth::redacted_opt;
use crate::crypto::sha1_hex;
use connectllm_core::SecretString;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AwsSsoSessionConfig {
    pub name: String,
    pub start_url: String,
    pub region: String,
    pub registration_scopes: Option<String>,
}

#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct AwsProfileConfig {
    pub region: Option<String>,
    pub aws_access_key_id: Option<String>,
    pub aws_secret_access_key: Option<String>,
    pub aws_session_token: Option<String>,
    pub source_profile: Option<String>,
    pub role_arn: Option<String>,
    pub role_session_name: Option<String>,
    pub external_id: Option<String>,
    pub credential_source: Option<String>,
    pub credential_process: Option<String>,
    pub web_identity_token_file: Option<String>,
    pub sso_session: Option<String>,
    pub sso_start_url: Option<String>,
    pub sso_region: Option<String>,
    pub sso_account_id: Option<String>,
    pub sso_role_name: Option<String>,
}

impl std::fmt::Debug for AwsProfileConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwsProfileConfig")
            .field("region", &self.region)
            .field("aws_access_key_id", &self.aws_access_key_id)
            .field(
                "aws_secret_access_key",
                &redacted_opt(&self.aws_secret_access_key),
            )
            .field("aws_session_token", &redacted_opt(&self.aws_session_token))
            .field("source_profile", &self.source_profile)
            .field("role_arn", &self.role_arn)
            .field("role_session_name", &self.role_session_name)
            .field("external_id", &self.external_id)
            .field("credential_source", &self.credential_source)
            .field("credential_process", &self.credential_process)
            .field("web_identity_token_file", &self.web_identity_token_file)
            .field("sso_session", &self.sso_session)
            .field("sso_start_url", &self.sso_start_url)
            .field("sso_region", &self.sso_region)
            .field("sso_account_id", &self.sso_account_id)
            .field("sso_role_name", &self.sso_role_name)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AwsConfigFile {
    pub profiles: BTreeMap<String, AwsProfileConfig>,
    pub sso_sessions: BTreeMap<String, AwsSsoSessionConfig>,
}

/// Strips comments from one line of an AWS shared config or credentials file, following the
/// AWS SDKs' shared-file rules: a line whose first non-blank character is `#` or `;` is a
/// comment; in a `[section]` header a comment may start anywhere; in a `key = value` line a
/// `#` or `;` starts a comment only when preceded by whitespace, so values such as
/// `https://example.awsapps.com/start#/` keep their `#`.
fn strip_ini_comment(raw_line: &str) -> &str {
    let line = raw_line.trim();
    if line.starts_with(['#', ';']) {
        return "";
    }
    let is_section = line.starts_with('[');
    let mut prev_whitespace = false;
    for (idx, ch) in line.char_indices() {
        if matches!(ch, '#' | ';') && (is_section || prev_whitespace) {
            return line[..idx].trim();
        }
        prev_whitespace = ch.is_whitespace();
    }
    line
}

/// Parses `~/.aws/config` INI content into `[default]` / `[profile <name>]` profiles and
/// `[sso-session <name>]` sections.
pub(crate) fn parse_aws_config_ini(content: &str) -> AwsConfigFile {
    enum Section {
        None,
        Profile(String),
        SsoSession(String),
    }

    let mut cfg = AwsConfigFile::default();
    let mut current = Section::None;

    for raw_line in content.lines() {
        let line = strip_ini_comment(raw_line);
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            if let Some(name) = header.strip_prefix("sso-session ") {
                let name = name.trim().to_string();
                cfg.sso_sessions
                    .entry(name.clone())
                    .or_insert_with(|| AwsSsoSessionConfig {
                        name: name.clone(),
                        ..Default::default()
                    });
                current = Section::SsoSession(name);
            } else {
                let name = header
                    .strip_prefix("profile ")
                    .unwrap_or(header)
                    .trim()
                    .to_string();
                cfg.profiles.entry(name.clone()).or_default();
                current = Section::Profile(name);
            }
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().to_string();
        if val.is_empty() {
            continue;
        }
        match &current {
            Section::None => {}
            Section::SsoSession(name) => {
                if let Some(sess) = cfg.sso_sessions.get_mut(name) {
                    match key.as_str() {
                        "sso_start_url" => sess.start_url = val,
                        "sso_region" => sess.region = val,
                        "sso_registration_scopes" => sess.registration_scopes = Some(val),
                        _ => {}
                    }
                }
            }
            Section::Profile(name) => {
                if let Some(prof) = cfg.profiles.get_mut(name) {
                    match key.as_str() {
                        "region" => prof.region = Some(val),
                        "aws_access_key_id" => prof.aws_access_key_id = Some(val),
                        "aws_secret_access_key" => prof.aws_secret_access_key = Some(val),
                        "aws_session_token" => prof.aws_session_token = Some(val),
                        "source_profile" => prof.source_profile = Some(val),
                        "role_arn" => prof.role_arn = Some(val),
                        "role_session_name" => prof.role_session_name = Some(val),
                        "external_id" => prof.external_id = Some(val),
                        "credential_source" => prof.credential_source = Some(val),
                        "credential_process" => prof.credential_process = Some(val),
                        "web_identity_token_file" => prof.web_identity_token_file = Some(val),
                        "sso_session" => prof.sso_session = Some(val),
                        "sso_start_url" => prof.sso_start_url = Some(val),
                        "sso_region" => prof.sso_region = Some(val),
                        "sso_account_id" => prof.sso_account_id = Some(val),
                        "sso_role_name" => prof.sso_role_name = Some(val),
                        _ => {}
                    }
                }
            }
        }
    }

    cfg
}

/// Resolves AWS region from `AWS_REGION`, `AWS_DEFAULT_REGION`, or `~/.aws/config`.
pub fn resolve_aws_region(profile: Option<&str>, config_path: Option<&Path>) -> Option<String> {
    if let Ok(r) = std::env::var("AWS_REGION")
        && !r.trim().is_empty()
    {
        return Some(r.trim().to_string());
    }
    if let Ok(r) = std::env::var("AWS_DEFAULT_REGION")
        && !r.trim().is_empty()
    {
        return Some(r.trim().to_string());
    }
    let resolved_path = config_path
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("AWS_CONFIG_FILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".aws/config")))?;
    let content = std::fs::read_to_string(resolved_path).ok()?;
    let cfg = parse_aws_config_ini(&content);
    let prof_name = profile
        .map(str::to_string)
        .or_else(|| {
            std::env::var("AWS_PROFILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "default".to_string());
    cfg.profiles.get(&prof_name).and_then(|p| p.region.clone())
}

/// Computes the AWS CLI / SDK SHA-1 hex cache key filename stem in `~/.aws/sso/cache/`.
pub(crate) fn aws_sso_cache_key(sso_session: Option<&str>, start_url: &str) -> String {
    if let Some(session) = sso_session {
        let trimmed = session.trim();
        if !trimmed.is_empty() {
            return sha1_hex(trimmed.as_bytes());
        }
    }
    sha1_hex(start_url.trim().as_bytes())
}

pub(crate) fn parse_aws_credentials_ini(content: &str, profile: &str) -> Option<AwsCredentials> {
    let mut in_target = false;
    let mut access_key: Option<String> = None;
    let mut secret_key: Option<String> = None;
    let mut session_token: Option<String> = None;

    for raw_line in content.lines() {
        let line = strip_ini_comment(raw_line);
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let section = line[1..line.len() - 1].trim();
            let normalized = section.strip_prefix("profile ").unwrap_or(section).trim();
            if in_target && access_key.is_some() && secret_key.is_some() {
                break;
            }
            in_target = normalized == profile;
            continue;
        }
        if !in_target {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            match key.as_str() {
                "aws_access_key_id" if !val.is_empty() => access_key = Some(val),
                "aws_secret_access_key" if !val.is_empty() => secret_key = Some(val),
                "aws_session_token" if !val.is_empty() => session_token = Some(val),
                _ => {}
            }
        }
    }

    Some(AwsCredentials {
        access_key_id: access_key?,
        secret_access_key: SecretString::from(secret_key?),
        session_token: session_token.map(SecretString::from),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ini_values_keep_hash_and_semicolon_unless_whitespace_precedes_them() {
        let cfg = parse_aws_config_ini(
            "# full-line comment\n\
             ; another\n\
             [profile sso] # header comment\n\
             sso_start_url = https://example.awsapps.com/start#/\n\
             sso_region = us-east-1 ; trailing comment\n\
             role_session_name = a;b#c\n",
        );
        let prof = &cfg.profiles["sso"];
        assert_eq!(
            prof.sso_start_url.as_deref(),
            Some("https://example.awsapps.com/start#/")
        );
        assert_eq!(prof.sso_region.as_deref(), Some("us-east-1"));
        assert_eq!(prof.role_session_name.as_deref(), Some("a;b#c"));

        let creds = parse_aws_credentials_ini(
            "[default]\naws_access_key_id = AKIDEXAMPLE\naws_secret_access_key = abc#def;ghi # note\n",
            "default",
        )
        .unwrap();
        assert_eq!(creds.secret_access_key.expose_secret(), "abc#def;ghi");
    }
}
