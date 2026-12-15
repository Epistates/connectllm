//! AWS STS `AssumeRole` and `AssumeRoleWithWebIdentity`.

use super::{
    AwsCredentials, AwsSigV4Signer, DefaultAwsCredentials, StaticAwsCredentials,
    aws_regional_endpoint,
};
use crate::auth::NoAuthSigner;
use crate::time::parse_rfc3339_epoch_secs;
use crate::transport::HttpTransport;
use connectllm_core::{CallContext, LlmError, SecretString};
use http::Method;
use serde::Deserialize;
use std::sync::Arc;

/// The `<Credentials>` element of an AWS STS response.
#[derive(Default, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct StsCredentialsXml {
    access_key_id: Option<String>,
    secret_access_key: Option<String>,
    session_token: Option<String>,
    expiration: Option<String>,
}

/// An AWS STS response envelope, such as `<AssumeRoleResponse>`. The root element's name is not
/// checked; the result element's name depends on the action.
#[derive(Deserialize)]
struct StsResponseXml {
    #[serde(
        rename = "AssumeRoleResult",
        alias = "AssumeRoleWithWebIdentityResult",
        alias = "AssumeRoleWithSAMLResult",
        alias = "AssumeRootResult",
        alias = "GetSessionTokenResult",
        alias = "GetFederationTokenResult"
    )]
    result: StsResultXml,
}

#[derive(Deserialize)]
struct StsResultXml {
    #[serde(rename = "Credentials")]
    credentials: StsCredentialsXml,
}

/// Parses AWS STS `AssumeRole` / `AssumeRoleWithWebIdentity` XML response `<Credentials>`.
///
/// Also accepts a bare `<Credentials>` element. Values are trimmed.
pub(crate) fn parse_sts_credentials_xml(
    xml: &[u8],
) -> Result<(AwsCredentials, Option<u64>), LlmError> {
    let text = String::from_utf8_lossy(xml);
    let parsed = quick_xml::de::from_str::<StsResponseXml>(&text)
        .map(|response| response.result.credentials)
        .or_else(|_| quick_xml::de::from_str::<StsCredentialsXml>(&text))
        .unwrap_or_default();
    let required = |value: Option<String>, tag: &str| {
        value
            .map(|v| v.trim().to_string())
            .ok_or_else(|| LlmError::auth_expired(format!("AWS STS XML response missing <{tag}>")))
    };
    let access_key_id = required(parsed.access_key_id, "AccessKeyId")?;
    let secret_access_key = required(parsed.secret_access_key, "SecretAccessKey")?;
    if access_key_id.is_empty() || secret_access_key.is_empty() {
        return Err(LlmError::auth_expired(
            "AWS STS XML response contained empty credentials",
        ));
    }
    let optional = |value: Option<String>| {
        value
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let session_token = optional(parsed.session_token).map(SecretString::from);
    let exp = optional(parsed.expiration)
        .as_deref()
        .and_then(parse_rfc3339_epoch_secs);
    Ok((
        AwsCredentials {
            access_key_id,
            secret_access_key: SecretString::from(secret_access_key),
            session_token,
        },
        exp,
    ))
}

impl DefaultAwsCredentials {
    pub(super) async fn assume_role(
        &self,
        sts_region: &str,
        source_creds: AwsCredentials,
        role_arn: &str,
        session_name: Option<&str>,
        external_id: Option<&str>,
    ) -> Result<(AwsCredentials, Option<u64>), LlmError> {
        let (sts_base, policy) =
            aws_regional_endpoint(self.sts_base_url.as_deref(), "sts", sts_region, "aws-sts")?;
        let url = HttpTransport::join_endpoint_url(&sts_base, "/")?;
        let signer = AwsSigV4Signer::new(
            sts_region,
            "sts",
            Arc::new(StaticAwsCredentials(source_creds)),
            policy,
        );
        let sess = session_name.unwrap_or("connectllm-session");
        let form_body = {
            let mut form = url::form_urlencoded::Serializer::new(String::new());
            form.append_pair("Action", "AssumeRole")
                .append_pair("Version", "2011-06-15")
                .append_pair("RoleArn", role_arn)
                .append_pair("RoleSessionName", sess);
            if let Some(ext) = external_id {
                form.append_pair("ExternalId", ext);
            }
            form.finish()
        };
        let transport = self.ensure_transport()?;
        let ctx = CallContext::pinned("aws-sts", "sts");
        let headers = vec![(
            "content-type".to_string(),
            "application/x-www-form-urlencoded".to_string(),
        )];
        let (_, _, resp) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-sts",
                None,
                &url,
                Method::POST,
                &headers,
                Some(form_body.into_bytes()),
            )
            .await?;
        parse_sts_credentials_xml(&resp)
    }

    pub(super) async fn assume_role_with_web_identity(
        &self,
        sts_region: &str,
        role_arn: &str,
        token_file: &str,
        session_name: Option<&str>,
    ) -> Result<(AwsCredentials, Option<u64>), LlmError> {
        let token = tokio::fs::read_to_string(token_file).await.map_err(|err| {
            LlmError::auth_expired(format!(
                "failed reading AWS web identity token file `{token_file}`: {err}"
            ))
        })?;
        let token = token.trim();
        if token.is_empty() {
            return Err(LlmError::auth_expired(format!(
                "AWS web identity token file `{token_file}` is empty"
            )));
        }
        let (sts_base, policy) =
            aws_regional_endpoint(self.sts_base_url.as_deref(), "sts", sts_region, "aws-sts")?;
        let url = HttpTransport::join_endpoint_url(&sts_base, "/")?;
        let signer = NoAuthSigner::with_policy(policy);
        let sess = session_name.unwrap_or("connectllm-session");
        let form_body = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("Action", "AssumeRoleWithWebIdentity")
            .append_pair("Version", "2011-06-15")
            .append_pair("RoleArn", role_arn)
            .append_pair("RoleSessionName", sess)
            .append_pair("WebIdentityToken", token)
            .finish();
        let transport = self.ensure_transport()?;
        let ctx = CallContext::pinned("aws-sts", "sts");
        let headers = vec![(
            "content-type".to_string(),
            "application/x-www-form-urlencoded".to_string(),
        )];
        let (_, _, resp) = transport
            .send_json(
                &ctx,
                &signer,
                "aws-sts",
                None,
                &url,
                Method::POST,
                &headers,
                Some(form_body.into_bytes()),
            )
            .await?;
        parse_sts_credentials_xml(&resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sts_credentials_xml_from_assume_role_responses() {
        let assume_role = br#"<AssumeRoleResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">
  <AssumeRoleResult>
    <SourceIdentity>Alice</SourceIdentity>
    <AssumedRoleUser>
      <Arn>arn:aws:sts::123456789012:assumed-role/demo/TestAR</Arn>
      <AssumedRoleId>ARO123EXAMPLE123:TestAR</AssumedRoleId>
    </AssumedRoleUser>
    <Credentials>
      <AccessKeyId> ASIAIOSFODNN7EXAMPLE </AccessKeyId>
      <SecretAccessKey>wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKEY&lt;&gt;&quot;&apos;</SecretAccessKey>
      <SessionToken>
       AQoDYXdzEPT//////////wEXAMPLEtc764bNrC9SAPBSM22wDOk4x4HIZ8j4FZTwdQW
      </SessionToken>
      <Expiration>2026-12-05T12:00:00.359Z</Expiration>
    </Credentials>
    <PackedPolicySize>6</PackedPolicySize>
  </AssumeRoleResult>
  <ResponseMetadata>
    <RequestId>c6104cbe-af31-11e0-8154-cbc7ccf896c7</RequestId>
  </ResponseMetadata>
</AssumeRoleResponse>"#;
        let (creds, exp) = parse_sts_credentials_xml(assume_role).unwrap();
        assert_eq!(creds.access_key_id, "ASIAIOSFODNN7EXAMPLE");
        assert_eq!(
            creds.secret_access_key.expose_secret(),
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKEY<>\"'"
        );
        assert_eq!(
            creds.session_token.as_ref().unwrap().expose_secret(),
            "AQoDYXdzEPT//////////wEXAMPLEtc764bNrC9SAPBSM22wDOk4x4HIZ8j4FZTwdQW"
        );
        assert_eq!(exp, Some(1_796_472_000));

        let web_identity = br#"<AssumeRoleWithWebIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">
  <AssumeRoleWithWebIdentityResult>
    <SubjectFromWebIdentityToken>amzn1.account.AF6RHO7KZU5XRVQJGXK6HB56KR2A</SubjectFromWebIdentityToken>
    <Credentials>
      <SessionToken>WEBTOKEN</SessionToken>
      <SecretAccessKey>WEBSECRET</SecretAccessKey>
      <Expiration>2026-12-05T12:00:00Z</Expiration>
      <AccessKeyId>ASIAWEB</AccessKeyId>
    </Credentials>
    <Provider>www.amazon.com</Provider>
  </AssumeRoleWithWebIdentityResult>
</AssumeRoleWithWebIdentityResponse>"#;
        let (creds, exp) = parse_sts_credentials_xml(web_identity).unwrap();
        assert_eq!(creds.access_key_id, "ASIAWEB");
        assert_eq!(creds.secret_access_key.expose_secret(), "WEBSECRET");
        assert_eq!(
            creds.session_token.as_ref().unwrap().expose_secret(),
            "WEBTOKEN"
        );
        assert_eq!(exp, Some(1_796_472_000));

        let (creds, exp) = parse_sts_credentials_xml(
            b"<Credentials><AccessKeyId>AK</AccessKeyId><SecretAccessKey>SK</SecretAccessKey>\
              <SessionToken> </SessionToken><Expiration>soon</Expiration></Credentials>",
        )
        .unwrap();
        assert_eq!(creds.access_key_id, "AK");
        assert!(creds.session_token.is_none());
        assert_eq!(exp, None);

        let err = |xml: &[u8]| match parse_sts_credentials_xml(xml).unwrap_err() {
            LlmError::AuthExpired { message, .. } => message,
            other => panic!("unexpected error {other:?}"),
        };
        assert!(
            err(b"<ErrorResponse><Error><Code>AccessDenied</Code></Error></ErrorResponse>")
                .contains("missing <AccessKeyId>")
        );
        assert!(
            err(b"<Credentials><AccessKeyId>AK</AccessKeyId></Credentials>")
                .contains("missing <SecretAccessKey>")
        );
        assert!(err(
            b"<Credentials><AccessKeyId> </AccessKeyId><SecretAccessKey>SK</SecretAccessKey></Credentials>"
        )
        .contains("empty credentials"));
    }
}
