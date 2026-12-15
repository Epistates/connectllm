//! AWS: SigV4 signing and the credential provider chain.

//!
//! With `gcp-auth` alone, only the SigV4 signing steps ([`sigv4::SigV4Scope`]) and region
//! validation are built, for GCP workload identity federation from AWS.

#[cfg(feature = "aws-auth")]
use connectllm_core::TrustedHostPolicy;
use connectllm_core::{ErrorProvenance, LlmError};

#[cfg(feature = "aws-auth")]
pub(crate) mod config;
#[cfg(feature = "aws-auth")]
mod credentials;
#[cfg(feature = "aws-auth")]
pub(crate) mod imds;
#[cfg(feature = "aws-auth")]
pub(crate) mod process;
pub(crate) mod sigv4;
#[cfg(feature = "aws-auth")]
mod sso;
#[cfg(feature = "aws-auth")]
pub(crate) mod sts;

#[cfg(feature = "aws-auth")]
pub use config::resolve_aws_region;
#[cfg(feature = "aws-auth")]
pub use credentials::{
    AwsCredentials, AwsCredentialsProvider, DefaultAwsCredentials, EnvAwsCredentials,
    StaticAwsCredentials,
};
#[cfg(feature = "aws-auth")]
pub use sigv4::AwsSigV4Signer;

/// Checks an AWS region or SSO region against `^[a-z0-9-]{1,32}$` before it is formatted
/// into a hostname, so a value such as `evil.com/` or `x#` can never change the host.
pub(crate) fn validate_aws_region(region: &str, label: &str) -> Result<(), LlmError> {
    let valid = (1..=32).contains(&region.len())
        && region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if valid {
        Ok(())
    } else {
        Err(LlmError::InvalidRequest {
            message: format!("invalid AWS region `{region}` for {label}"),
            provenance: Box::new(ErrorProvenance::for_endpoint(label)),
        })
    }
}

/// Base URL and host policy for an AWS regional service (`sts`, `oidc`, `portal.sso`).
/// An explicit base-URL override is trusted as configured. Otherwise the region is validated
/// and the policy is pinned to exactly `https://{service}.{region}.amazonaws.com`.
#[cfg(feature = "aws-auth")]
fn aws_regional_endpoint(
    override_base: Option<&str>,
    service: &str,
    region: &str,
    label: &str,
) -> Result<(String, TrustedHostPolicy), LlmError> {
    if let Some(base) = override_base {
        return Ok((base.to_string(), TrustedHostPolicy::for_base_url(base)?));
    }
    validate_aws_region(region, label)?;
    let host = format!("{service}.{region}.amazonaws.com");
    Ok((
        format!("https://{host}"),
        TrustedHostPolicy::https_hosts([host]),
    ))
}

#[cfg(all(test, feature = "aws-auth"))]
mod tests {
    use super::*;

    #[test]
    fn regions_are_validated_and_hosts_pinned() {
        for bad in [
            "",
            "evil.com/",
            "us-east-1.evil.com",
            "x#",
            "US-EAST-1",
            &"a".repeat(33),
        ] {
            assert!(
                aws_regional_endpoint(None, "sts", bad, "aws-sts").is_err(),
                "{bad}"
            );
        }
        let (base, policy) =
            aws_regional_endpoint(None, "oidc", "eu-west-1", "aws-sso-oidc").unwrap();
        assert_eq!(base, "https://oidc.eu-west-1.amazonaws.com");
        assert!(
            policy
                .validate_url("https://oidc.eu-west-1.amazonaws.com/token")
                .is_ok()
        );
        assert!(
            policy
                .validate_url("https://oidc.us-east-1.amazonaws.com/token")
                .is_err()
        );
        assert!(
            policy
                .validate_url("https://evil.amazonaws.com/token")
                .is_err()
        );
    }
}
