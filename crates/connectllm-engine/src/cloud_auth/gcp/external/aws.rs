//! AWS-sourced workload identity federation (`credential_source.environment_id: "aws1"`).
//!
//! Follows Google's AIP-4117 (<https://google.aip.dev/auth/4117>) and the google-auth
//! libraries: the region and AWS credentials come from the environment or the EC2 instance
//! metadata service (IMDSv2 when `imdsv2_session_token_url` is set), and the subject token is
//! a SigV4-signed STS `GetCallerIdentity` request that Google's STS replays to AWS. The request
//! is signed here and never sent.

use super::invalid;
use crate::auth::NoAuthSigner;
use crate::cloud_auth::aws::sigv4::SigV4Scope;
use crate::cloud_auth::aws::validate_aws_region;
use crate::cloud_auth::gcp::Env;
use crate::cloud_auth::{metadata_transport, now_epoch_secs};
use crate::crypto::sha256_hex;
use crate::time::format_amz_utc;
use crate::transport::{HttpTransport, URI_ENCODE_SET};
use connectllm_core::{CallContext, LlmError, SecretString, TrustedHostPolicy};
use http::Method;
use percent_encoding::{AsciiSet, utf8_percent_encode};
use serde::Deserialize;

/// The IMDSv2 session token lifetime the google-auth libraries ask for: the token is used at
/// once, so five minutes is plenty.
const IMDSV2_TOKEN_TTL_SECONDS: &str = "300";
/// What Python's `urllib.parse.quote` leaves as is: the unreserved set and `/`. The
/// google-auth libraries percent-encode the serialized request this way.
const SUBJECT_TOKEN_ENCODE_SET: &AsciiSet = &URI_ENCODE_SET.remove(b'/');

/// The AWS fields of a `credential_source`.
pub(super) struct AwsSource<'a> {
    pub environment_id: &'a str,
    pub region_url: Option<&'a str>,
    pub url: Option<&'a str>,
    pub regional_cred_verification_url: Option<&'a str>,
    pub imdsv2_session_token_url: Option<&'a str>,
}

/// AWS credentials for signing. Secrets stay in `SecretString`.
struct AwsKeys {
    access_key_id: String,
    secret_access_key: SecretString,
    session_token: Option<SecretString>,
}

/// Instance metadata requests: no proxy, pinned to the metadata address (or loopback, for
/// tests), with the IMDSv2 session token fetched once, and only when a request needs it.
struct Metadata<'a> {
    transport: HttpTransport,
    session_token_url: Option<&'a str>,
    session_token: Option<SecretString>,
}

impl<'a> Metadata<'a> {
    fn new(session_token_url: Option<&'a str>) -> Result<Self, LlmError> {
        Ok(Self {
            transport: metadata_transport()?,
            session_token_url: session_token_url.filter(|u| !u.trim().is_empty()),
            session_token: None,
        })
    }

    /// The policy for a metadata URL. AIP-4117 allows only the EC2 metadata addresses
    /// `169.254.169.254` and `fd00:ec2::254`; like the engine's own IMDS source, only the IPv4
    /// address is supported, and loopback for local fakes.
    fn policy(url: &str, field: &str) -> Result<TrustedHostPolicy, LlmError> {
        let uri: http::Uri = url
            .parse()
            .map_err(|err| invalid(&format!("credential_source.{field} `{url}`"), err))?;
        let host = uri.host().unwrap_or_default().to_ascii_lowercase();
        match host.as_str() {
            "169.254.169.254" => Ok(TrustedHostPolicy::aws_imds_only()),
            "localhost" | "127.0.0.1" | "::1" | "[::1]" => Ok(TrustedHostPolicy::localhost_only()),
            _ => Err(LlmError::auth_expired(format!(
                "GCP AWS credential_source.{field} must be the EC2 metadata address 169.254.169.254 (the IPv6 address is not supported), not `{host}`"
            ))),
        }
    }

    async fn send(
        &self,
        url: &str,
        field: &str,
        method: Method,
        headers: &[(String, String)],
    ) -> Result<bytes::Bytes, LlmError> {
        let signer = NoAuthSigner::with_policy(Self::policy(url, field)?);
        let ctx = CallContext::pinned("gcp-aws-imds", "imds");
        let (_, _, bytes) = crate::accounting::detached(self.transport.send_json(
            &ctx,
            &signer,
            "gcp-aws-imds",
            None,
            url,
            method,
            headers,
            None,
        ))
        .await?;
        Ok(bytes)
    }

    /// A `GET` of `url`, with the IMDSv2 session token when the file names a token URL.
    async fn get(&mut self, url: &str, field: &str) -> Result<String, LlmError> {
        let mut headers = Vec::new();
        if let Some(token_url) = self.session_token_url {
            if self.session_token.is_none() {
                let token = self
                    .send(
                        token_url,
                        "imdsv2_session_token_url",
                        Method::PUT,
                        &[(
                            "x-aws-ec2-metadata-token-ttl-seconds".to_string(),
                            IMDSV2_TOKEN_TTL_SECONDS.to_string(),
                        )],
                    )
                    .await?;
                let token = String::from_utf8_lossy(&token).trim().to_string();
                if token.is_empty() {
                    return Err(LlmError::auth_expired(
                        "AWS IMDSv2 returned an empty session token",
                    ));
                }
                self.session_token = Some(SecretString::from(token));
            }
            if let Some(token) = &self.session_token {
                headers.push((
                    "x-aws-ec2-metadata-token".to_string(),
                    token.expose_secret().to_string(),
                ));
            }
        }
        let body = self.send(url, field, Method::GET, &headers).await?;
        String::from_utf8(body.to_vec()).map_err(|err| invalid(&format!("AWS {field}"), err))
    }
}

fn env_var(env: Env<'_>, name: &str) -> Option<String> {
    env(name).filter(|v| !v.trim().is_empty())
}

/// Checks `environment_id` (`aws1`; a later version needs a newer library) and returns the
/// verification URL.
fn validate<'a>(source: &AwsSource<'a>) -> Result<&'a str, LlmError> {
    let version = source
        .environment_id
        .strip_prefix("aws")
        .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()));
    let Some(version) = version else {
        return Err(LlmError::auth_expired(format!(
            "GCP external_account credential_source.environment_id `{}` is not an AWS environment",
            source.environment_id
        )));
    };
    if version.parse::<u32>().ok() != Some(1) {
        return Err(LlmError::auth_expired(format!(
            "GCP AWS credential_source version `{version}` is not supported by this version of connectllm; upgrade it"
        )));
    }
    source
        .regional_cred_verification_url
        .filter(|u| !u.trim().is_empty())
        .ok_or_else(|| {
            LlmError::auth_expired("GCP AWS credential_source needs regional_cred_verification_url")
        })
}

/// The AWS region: `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the availability zone from
/// `region_url` without its last letter (`us-east-2b` is in `us-east-2`).
async fn region(
    source: &AwsSource<'_>,
    metadata: &mut Metadata<'_>,
    env: Env<'_>,
) -> Result<String, LlmError> {
    let region = match env_var(env, "AWS_REGION").or_else(|| env_var(env, "AWS_DEFAULT_REGION")) {
        Some(region) => region.trim().to_string(),
        None => {
            let url = source
                .region_url
                .filter(|u| !u.trim().is_empty())
                .ok_or_else(|| {
                    LlmError::auth_expired(
                        "cannot determine the AWS region: set AWS_REGION or credential_source.region_url",
                    )
                })?;
            let zone = metadata.get(url, "region_url").await?;
            let zone = zone.trim();
            let mut chars = zone.chars();
            chars.next_back();
            chars.as_str().to_string()
        }
    };
    validate_aws_region(&region, "gcp-aws-sts")?;
    Ok(region)
}

/// AWS credentials: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (with `AWS_SESSION_TOKEN`),
/// else the instance role's credentials from the metadata service at `url`.
async fn keys(
    source: &AwsSource<'_>,
    metadata: &mut Metadata<'_>,
    env: Env<'_>,
) -> Result<AwsKeys, LlmError> {
    if let (Some(id), Some(secret)) = (
        env_var(env, "AWS_ACCESS_KEY_ID"),
        env_var(env, "AWS_SECRET_ACCESS_KEY"),
    ) {
        return Ok(AwsKeys {
            access_key_id: id.trim().to_string(),
            secret_access_key: SecretString::from(secret.trim().to_string()),
            session_token: env_var(env, "AWS_SESSION_TOKEN")
                .map(|t| SecretString::from(t.trim().to_string())),
        });
    }
    let url = source.url.filter(|u| !u.trim().is_empty()).ok_or_else(|| {
        LlmError::auth_expired(
            "no AWS credentials: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY or credential_source.url",
        )
    })?;
    let base = url.trim_end_matches('/');
    let roles = metadata.get(base, "url").await?;
    let role = roles
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| LlmError::auth_expired("AWS instance metadata returned no IAM role"))?
        .to_string();
    let creds_url = format!("{base}/{}", utf8_percent_encode(&role, URI_ENCODE_SET));
    let body = metadata.get(&creds_url, "url").await?;

    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct RoleCredentials {
        access_key_id: String,
        secret_access_key: String,
        #[serde(default)]
        token: Option<String>,
    }
    let body = zeroize::Zeroizing::new(body);
    let creds: RoleCredentials = serde_json::from_str(&body)
        .map_err(|err| invalid("AWS instance metadata credentials", err))?;
    let keys = AwsKeys {
        access_key_id: creds.access_key_id,
        secret_access_key: SecretString::from(creds.secret_access_key),
        session_token: creds
            .token
            .filter(|t| !t.is_empty())
            .map(SecretString::from),
    };
    if keys.access_key_id.trim().is_empty() || keys.secret_access_key.is_empty() {
        return Err(LlmError::auth_expired(
            "AWS instance metadata credentials have no AccessKeyId or SecretAccessKey",
        ));
    }
    Ok(keys)
}

/// The subject token: an STS `GetCallerIdentity` request for `region`, signed at `amz_date`
/// with `keys`, serialized as Google's STS expects and percent-encoded.
///
/// `x-goog-cloud-target-resource` (the audience) is signed, as Google recommends and as the
/// Java, Go and Rust libraries do; the headers are listed in the order the Python library
/// uses.
fn signed_request(
    verification_url: &str,
    region: &str,
    audience: &str,
    keys: &AwsKeys,
    amz_date: &str,
) -> Result<SecretString, LlmError> {
    let url = verification_url.replace("{region}", region);
    let parsed = url::Url::parse(&url)
        .map_err(|err| invalid(&format!("regional_cred_verification_url `{url}`"), err))?;
    let host = match (parsed.scheme(), parsed.host_str()) {
        ("https", Some(host)) if !host.is_empty() => match parsed.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_string(),
        },
        _ => {
            return Err(LlmError::auth_expired(format!(
                "GCP AWS regional_cred_verification_url `{url}` must be an https URL"
            )));
        }
    };
    let mut headers: Vec<(&str, &str)> = vec![
        ("host", &host),
        ("x-amz-date", amz_date),
        ("x-goog-cloud-target-resource", audience),
    ];
    if let Some(token) = &keys.session_token {
        headers.push(("x-amz-security-token", token.expose_secret()));
    }
    // GetCallerIdentity is an STS call whatever the host is named (FIPS, VPC endpoints).
    let scope = SigV4Scope {
        region,
        service: "sts",
    };
    let (canonical, signed_headers) = scope.canonical_request(
        "POST",
        parsed.path(),
        parsed.query().unwrap_or(""),
        headers.iter().copied(),
        &sha256_hex(b""),
    );
    let authorization = scope.authorization(
        &canonical,
        &signed_headers,
        &keys.access_key_id,
        &keys.secret_access_key,
        amz_date,
    );

    let header = |key: &str, value: &str| serde_json::json!({ "key": key, "value": value });
    let mut list = vec![
        header("Authorization", &authorization),
        header("host", &host),
        header("x-amz-date", amz_date),
    ];
    if let Some(token) = &keys.session_token {
        list.push(header("x-amz-security-token", token.expose_secret()));
    }
    list.push(header("x-goog-cloud-target-resource", audience));
    // `serde_json::Map` keeps keys sorted, as Python's `json.dumps(..., sort_keys=True)` does.
    let request = serde_json::json!({ "headers": list, "method": "POST", "url": url });
    let json = serde_json::to_string(&request).map_err(|err| invalid("AWS subject token", err))?;
    Ok(SecretString::from(
        utf8_percent_encode(&json, SUBJECT_TOKEN_ENCODE_SET).to_string(),
    ))
}

/// The subject token for an AWS `credential_source`.
pub(super) async fn subject_token(
    source: &AwsSource<'_>,
    audience: &str,
    env: Env<'_>,
) -> Result<SecretString, LlmError> {
    subject_token_at(source, audience, env, &format_amz_utc(now_epoch_secs())).await
}

pub(super) async fn subject_token_at(
    source: &AwsSource<'_>,
    audience: &str,
    env: Env<'_>,
    amz_date: &str,
) -> Result<SecretString, LlmError> {
    let verification_url = validate(source)?;
    let mut metadata = Metadata::new(source.imdsv2_session_token_url)?;
    let region = region(source, &mut metadata, env).await?;
    let keys = keys(source, &mut metadata, env).await?;
    signed_request(verification_url, &region, audience, &keys, amz_date)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(environment_id: &str) -> AwsSource<'_> {
        AwsSource {
            environment_id,
            region_url: None,
            url: None,
            regional_cred_verification_url: Some(
                "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15",
            ),
            imdsv2_session_token_url: None,
        }
    }

    #[test]
    fn only_aws1_with_a_verification_url_is_accepted() {
        assert!(validate(&source("aws1")).is_ok());
        let err = validate(&source("aws2")).unwrap_err().to_string();
        assert!(err.contains("upgrade"), "{err}");
        for bad in ["", "aws", "azure1", "aws1x", "xaws1"] {
            assert!(validate(&source(bad)).is_err(), "{bad}");
        }
        let mut no_url = source("aws1");
        no_url.regional_cred_verification_url = None;
        assert!(validate(&no_url).is_err());
    }

    #[test]
    fn metadata_urls_are_limited_to_the_ec2_metadata_addresses() {
        for ok in [
            "http://169.254.169.254/latest/meta-data/placement/availability-zone",
            "http://127.0.0.1:8080/x",
        ] {
            let policy = Metadata::policy(ok, "url").unwrap();
            assert!(policy.validate_url(ok).is_ok(), "{ok}");
        }
        for bad in [
            "http://169.254.169.253/latest",
            "http://[fd00:ec2::254]/latest/api/token",
            "https://evil.example/latest",
            "http://metadata.google.internal/x",
        ] {
            assert!(Metadata::policy(bad, "url").is_err(), "{bad}");
        }
    }
}
