//! Credentials from a profile's `credential_process` command.

use super::AwsCredentials;
use crate::time::parse_rfc3339_epoch_secs;
use connectllm_core::{LlmError, SecretString};
use serde::Deserialize;
use std::time::Duration;

/// Splits a `credential_process` command string into argv tokens without invoking a shell.
pub(crate) fn parse_shell_words(cmd: &str) -> Result<Vec<String>, LlmError> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_arg = false;
    let mut quote: Option<char> = None;
    let mut chars = cmd.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    // POSIX `shlex.split` (what botocore uses): inside double quotes a backslash
                    // escapes only `"` and `\`; before anything else it is kept literally.
                    match chars.next() {
                        Some(next @ ('"' | '\\')) => cur.push(next),
                        Some(next) => {
                            cur.push('\\');
                            cur.push(next);
                        }
                        None => {
                            return Err(LlmError::invalid_request(
                                "unterminated escape in AWS credential_process command",
                            ));
                        }
                    }
                } else {
                    cur.push(ch);
                }
            }
            Some(_) => unreachable!(),
            None => {
                if ch.is_ascii_whitespace() {
                    if in_arg {
                        args.push(std::mem::take(&mut cur));
                        in_arg = false;
                    }
                } else if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    in_arg = true;
                } else if ch == '\\' {
                    in_arg = true;
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    } else {
                        return Err(LlmError::invalid_request(
                            "trailing backslash in AWS credential_process command",
                        ));
                    }
                } else {
                    in_arg = true;
                    cur.push(ch);
                }
            }
        }
    }

    if quote.is_some() {
        return Err(LlmError::invalid_request(
            "unterminated quote in AWS credential_process command",
        ));
    }
    if in_arg {
        args.push(cur);
    }
    if args.is_empty() {
        return Err(LlmError::invalid_request(
            "empty AWS credential_process command",
        ));
    }
    Ok(args)
}

fn parse_credential_process_json(bytes: &[u8]) -> Result<(AwsCredentials, Option<u64>), LlmError> {
    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct ProcCreds {
        version: u32,
        access_key_id: String,
        secret_access_key: String,
        #[serde(default)]
        session_token: Option<String>,
        #[serde(default)]
        expiration: Option<String>,
    }
    let parsed: ProcCreds = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::auth_expired(format!("invalid AWS credential_process JSON: {err}"))
    })?;
    if parsed.version != 1 {
        return Err(LlmError::auth_expired(format!(
            "unsupported AWS credential_process version {}",
            parsed.version
        )));
    }
    if parsed.access_key_id.trim().is_empty() || parsed.secret_access_key.trim().is_empty() {
        return Err(LlmError::auth_expired(
            "AWS credential_process JSON missing AccessKeyId or SecretAccessKey",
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
                .session_token
                .filter(|t| !t.trim().is_empty())
                .map(SecretString::from),
        },
        exp,
    ))
}

pub(super) async fn run_credential_process(
    cmd: &str,
) -> Result<(AwsCredentials, Option<u64>), LlmError> {
    const MAX_PROC_OUTPUT_BYTES: usize = 64 * 1024;
    const MAX_PROC_STDERR_BYTES: usize = 512;
    let argv = parse_shell_words(cmd)?;
    let mut command = tokio::process::Command::new(&argv[0]);
    if argv.len() > 1 {
        command.args(&argv[1..]);
    }
    command.kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(30), command.output())
        .await
        .map_err(|_| LlmError::transient("AWS credential_process timed out after 30s"))?
        .map_err(|err| {
            LlmError::auth_expired(format!(
                "failed spawning AWS credential_process `{}`: {err}",
                argv[0]
            ))
        })?;

    if !out.status.success() {
        // stderr may echo secrets or be arbitrarily long: keep a short, redacted excerpt.
        let stderr_head = &out.stderr[..out.stderr.len().min(MAX_PROC_STDERR_BYTES)];
        let stderr = crate::transport::redact_secrets(String::from_utf8_lossy(stderr_head).trim());
        return Err(LlmError::auth_expired(format!(
            "AWS credential_process exited with {}: {stderr}",
            out.status,
        )));
    }
    if out.stdout.len() > MAX_PROC_OUTPUT_BYTES {
        return Err(LlmError::auth_expired(format!(
            "AWS credential_process stdout exceeded {MAX_PROC_OUTPUT_BYTES} bytes"
        )));
    }
    parse_credential_process_json(&out.stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn credential_process_stderr_is_redacted_and_truncated() {
        let long = "x".repeat(4_000);
        let cmd = format!(
            "sh -c 'echo token sk-abcdefghijklmnopqrstuvwxyz0123 AKIAIOSFODNN7EXAMPLE {long} >&2; exit 3'"
        );
        let err = run_credential_process(&cmd).await.unwrap_err();
        let msg = err.to_string();
        assert!(!msg.contains("abcdefghijklmnopqrstuvwxyz0123"), "{msg}");
        assert!(!msg.contains("IOSFODNN7EXAMPLE"), "{msg}");
        assert!(msg.len() < 1_200, "{}", msg.len());
    }
}
