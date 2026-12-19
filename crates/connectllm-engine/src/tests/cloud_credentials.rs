//! Cloud credential sources against loopback fakes: every GCP ADC credential type, Azure
//! client secret, workload identity and managed identity, and token lifetimes in the caching
//! signer. Environment lookups are injected, so no test touches the process environment.

use super::common::{CapturedReq, MockHttpServer, MockResp, TempDirGuard};
use crate::auth::{AccessToken, DynamicTokenSigner, TokenSource, refresh_after};
use connectllm_core::{AuthSigner, BoxFuture, LlmError, SecretString, TrustedHostPolicy};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn form(req: &CapturedReq) -> HashMap<String, String> {
    url::form_urlencoded::parse(&req.body)
        .into_owned()
        .collect()
}

#[cfg(feature = "azure-auth")]
fn query(req: &CapturedReq) -> HashMap<String, String> {
    let q = req.target.split_once('?').map_or("", |(_, q)| q);
    url::form_urlencoded::parse(q.as_bytes())
        .into_owned()
        .collect()
}

fn path(req: &CapturedReq) -> &str {
    req.target.split('?').next().unwrap()
}

fn no_env(_: &str) -> Option<String> {
    None
}

#[test]
fn refresh_happens_about_five_minutes_before_expiry() {
    let hour = refresh_after(Duration::from_secs(3600));
    assert!(
        hour >= Duration::from_secs(3240) && hour <= Duration::from_secs(3300),
        "{hour:?}"
    );
    assert_eq!(
        refresh_after(Duration::from_secs(120)),
        Duration::from_secs(60)
    );
    assert_eq!(
        refresh_after(Duration::from_secs(60)),
        Duration::from_secs(30)
    );
    assert_eq!(refresh_after(Duration::ZERO), Duration::ZERO);
}

struct Lived {
    lifetime: Duration,
    fetches: AtomicUsize,
}

impl TokenSource for Lived {
    fn fetch_token<'a>(&'a self, _: bool) -> BoxFuture<'a, Result<SecretString, LlmError>> {
        Box::pin(async { unreachable!("the signer asks for access tokens") })
    }

    fn fetch_access_token<'a>(&'a self, _: bool) -> BoxFuture<'a, Result<AccessToken, LlmError>> {
        Box::pin(async move {
            let n = self.fetches.fetch_add(1, Ordering::SeqCst);
            Ok(AccessToken::new(format!("t{n}"))
                .with_expires_in(self.lifetime)
                .with_header(
                    http::HeaderName::from_static("x-goog-user-project"),
                    http::HeaderValue::from_static("quota"),
                ))
        })
    }
}

#[tokio::test]
async fn the_signer_honours_token_lifetimes_and_headers() {
    for (lifetime, fetches) in [(Duration::from_secs(3600), 1), (Duration::ZERO, 2)] {
        let source = Arc::new(Lived {
            lifetime,
            fetches: AtomicUsize::new(0),
        });
        let signer =
            DynamicTokenSigner::bearer(source.clone(), TrustedHostPolicy::localhost_only())
                .with_ttl(Duration::from_secs(3000));
        for _ in 0..2 {
            let mut req = http::Request::new(Vec::new());
            signer.sign_request(&mut req, false).await.unwrap();
            assert_eq!(req.headers()["x-goog-user-project"], "quota");
        }
        assert_eq!(
            source.fetches.load(Ordering::SeqCst),
            fetches,
            "{lifetime:?}"
        );
    }
}

/// Fetches slowly on the second call, so a refresh stays in flight.
struct SlowRefresh {
    fetches: AtomicUsize,
}

impl TokenSource for SlowRefresh {
    fn fetch_token<'a>(&'a self, _: bool) -> BoxFuture<'a, Result<SecretString, LlmError>> {
        Box::pin(async { unreachable!("the signer asks for access tokens") })
    }

    fn fetch_access_token<'a>(&'a self, _: bool) -> BoxFuture<'a, Result<AccessToken, LlmError>> {
        Box::pin(async move {
            let n = self.fetches.fetch_add(1, Ordering::SeqCst);
            if n == 1 {
                tokio::time::sleep(Duration::from_millis(1500)).await;
            }
            Ok(AccessToken::new(format!("t{n}")).with_expires_in(Duration::from_secs(3600)))
        })
    }
}

#[tokio::test]
async fn a_forced_refresh_does_not_block_readers_of_a_valid_token() {
    let source = Arc::new(SlowRefresh {
        fetches: AtomicUsize::new(0),
    });
    let signer = Arc::new(DynamicTokenSigner::bearer(
        source.clone(),
        TrustedHostPolicy::localhost_only(),
    ));
    let auth = |signer: Arc<DynamicTokenSigner>, refresh: bool| async move {
        let mut req = http::Request::new(Vec::new());
        signer.sign_request(&mut req, refresh).await.unwrap();
        req.headers()["authorization"].to_str().unwrap().to_string()
    };
    assert_eq!(auth(signer.clone(), false).await, "Bearer t0");

    let slow = tokio::spawn(auth(signer.clone(), true));
    while source.fetches.load(Ordering::SeqCst) < 2 {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let during = tokio::time::timeout(Duration::from_millis(500), auth(signer.clone(), false))
        .await
        .expect("a reader of a valid token waited for the refresh");
    assert_eq!(during, "Bearer t0");
    assert_eq!(slow.await.unwrap(), "Bearer t1");
    assert_eq!(auth(signer, false).await, "Bearer t1");
}

#[cfg(feature = "gcp-auth")]
mod gcp {
    use super::*;
    use crate::cloud_auth::GcpAdcTokenSource;
    use crate::cloud_auth::gcp::well_known_adc_path;

    fn source(adc: &Value, dir: &TempDirGuard) -> GcpAdcTokenSource {
        let path = dir.path().join("adc.json");
        std::fs::write(&path, serde_json::to_vec(adc).unwrap()).unwrap();
        let mut source =
            GcpAdcTokenSource::new(super::super::dummy_transport()).with_adc_path(path);
        source.loopback_endpoints = true;
        source
    }

    fn token_server() -> MockHttpServer {
        MockHttpServer::start(|req, _| match path(req) {
            "/token" => MockResp::json(
                200,
                json!({"access_token": "oauth-token", "expires_in": 3599, "token_type": "Bearer"}),
            ),
            "/v1/token" => MockResp::json(
                200,
                json!({"access_token": "sts-token", "expires_in": "1800",
                       "issued_token_type": "urn:ietf:params:oauth:token-type:access_token"}),
            ),
            "/subject" => MockResp::json(200, json!({"access_token": "url-subject"})),
            p if p.ends_with(":generateAccessToken") => {
                let expire =
                    crate::time::format_rfc3339_utc(crate::cloud_auth::now_epoch_secs() + 1200);
                MockResp::json(
                    200,
                    json!({"accessToken": "impersonated", "expireTime": expire}),
                )
            }
            _ => MockResp::json(404, json!({})),
        })
    }

    fn requests(server: &MockHttpServer) -> Vec<CapturedReq> {
        server.requests.lock().unwrap().clone()
    }

    #[tokio::test]
    async fn authorized_user_sends_its_quota_project_and_lifetime() {
        let server = token_server();
        let dir = TempDirGuard::new("gcp_user");
        let adc = json!({
            "type": "authorized_user", "client_id": "cid", "client_secret": "cs",
            "refresh_token": "rt", "token_uri": format!("{}/token", server.base_url),
            "quota_project_id": "billing-project"
        });
        let token = source(&adc, &dir)
            .fetch_with_env(true, &no_env)
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "oauth-token");
        assert_eq!(token.expires_in, Some(Duration::from_secs(3599)));
        assert_eq!(token.headers.len(), 1);
        assert_eq!(token.headers[0].0, "x-goog-user-project");
        assert_eq!(token.headers[0].1, "billing-project");
        let sent = form(&requests(&server)[0]);
        assert_eq!(sent["grant_type"], "refresh_token");
        assert_eq!(sent["refresh_token"], "rt");

        let env = |name: &str| (name == "GOOGLE_CLOUD_QUOTA_PROJECT").then(|| "override".into());
        let token = source(&adc, &dir).fetch_with_env(true, &env).await.unwrap();
        assert_eq!(token.headers[0].1, "override");
    }

    #[tokio::test]
    async fn file_sourced_workforce_federation_exchanges_at_sts() {
        let server = token_server();
        let dir = TempDirGuard::new("gcp_wif_file");
        let subject = dir.path().join("subject.jwt");
        std::fs::write(&subject, "file-subject\n").unwrap();
        let audience = "//iam.googleapis.com/locations/global/workforcePools/pool/providers/p";
        let adc = json!({
            "type": "external_account", "audience": audience,
            "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
            "token_url": format!("{}/v1/token", server.base_url),
            "workforce_pool_user_project": "user-project",
            "credential_source": {"file": subject}
        });
        let token = source(&adc, &dir)
            .fetch_with_env(false, &no_env)
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "sts-token");
        assert_eq!(token.expires_in, Some(Duration::from_secs(1800)));
        let sent = requests(&server);
        let body = form(&sent[0]);
        assert_eq!(
            body["grant_type"],
            "urn:ietf:params:oauth:grant-type:token-exchange"
        );
        assert_eq!(
            body["requested_token_type"],
            "urn:ietf:params:oauth:token-type:access_token"
        );
        assert_eq!(body["audience"], audience);
        assert_eq!(body["subject_token"], "file-subject");
        assert_eq!(
            body["scope"],
            "https://www.googleapis.com/auth/cloud-platform"
        );
        let options: Value = serde_json::from_str(&body["options"]).unwrap();
        assert_eq!(options, json!({"userProject": "user-project"}));
        assert!(!sent[0].headers.contains_key("authorization"));
    }

    #[tokio::test]
    async fn url_sourced_federation_with_client_auth_and_impersonation() {
        let server = token_server();
        let dir = TempDirGuard::new("gcp_wif_url");
        let adc = json!({
            "type": "external_account",
            "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/p/providers/azure",
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "token_url": format!("{}/v1/token", server.base_url),
            "client_id": "id", "client_secret": "secret",
            "workforce_pool_user_project": "ignored-with-client-auth",
            "service_account_impersonation_url": format!(
                "{}/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
                server.base_url
            ),
            "service_account_impersonation": {"token_lifetime_seconds": 600},
            "credential_source": {
                "url": format!("{}/subject", server.base_url),
                "headers": {"Metadata": "True"},
                "format": {"type": "json", "subject_token_field_name": "access_token"}
            }
        });
        let token = source(&adc, &dir)
            .fetch_with_env(false, &no_env)
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "impersonated");
        let lifetime = token.expires_in.unwrap();
        assert!(lifetime <= Duration::from_secs(1200) && lifetime >= Duration::from_secs(1190));
        let sent = requests(&server);
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[0].method, "GET");
        assert_eq!(sent[0].headers["metadata"], "True");
        let sts = form(&sent[1]);
        assert_eq!(sts["subject_token"], "url-subject");
        assert!(!sts.contains_key("options"));
        assert_eq!(sent[1].headers["authorization"], "Basic aWQ6c2VjcmV0");
        assert_eq!(sent[2].headers["authorization"], "Bearer sts-token");
        let body = sent[2].json();
        assert_eq!(body["lifetime"], "600s");
        assert_eq!(
            body["scope"],
            json!(["https://www.googleapis.com/auth/cloud-platform"])
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn executable_sourced_federation_runs_only_when_allowed() {
        use std::os::unix::fs::PermissionsExt;
        let server = token_server();
        let dir = TempDirGuard::new("gcp_wif_exe");
        let script = dir.path().join("token.sh");
        let expiry = crate::cloud_auth::now_epoch_secs() + 3600;
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '{{\"version\":1,\"success\":true,\"token_type\":\"urn:ietf:params:oauth:token-type:id_token\",\"id_token\":\"%s\",\"expiration_time\":{expiry}}}' \"$GOOGLE_EXTERNAL_ACCOUNT_AUDIENCE\"\n"
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let adc = json!({
            "type": "external_account", "audience": "aud-from-file",
            "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
            "token_url": format!("{}/v1/token", server.base_url),
            "credential_source": {"executable": {"command": script, "timeout_millis": 5000}}
        });
        let src = source(&adc, &dir);
        let err = src.fetch_with_env(false, &no_env).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES")
        );
        assert!(requests(&server).is_empty());

        let allow = |name: &str| {
            (name == "GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES").then(|| "1".to_string())
        };
        let token = src.fetch_with_env(false, &allow).await.unwrap();
        assert_eq!(token.token.expose_secret(), "sts-token");
        assert_eq!(
            form(&requests(&server)[0])["subject_token"],
            "aud-from-file"
        );
    }

    #[tokio::test]
    async fn impersonated_service_account_uses_its_source_credentials() {
        let server = token_server();
        let dir = TempDirGuard::new("gcp_impersonated");
        let adc = json!({
            "type": "impersonated_service_account",
            "service_account_impersonation_url": format!(
                "{}/v1/projects/-/serviceAccounts/target@p.iam.gserviceaccount.com:generateAccessToken",
                server.base_url
            ),
            "delegates": ["projects/-/serviceAccounts/middle@p.iam.gserviceaccount.com"],
            "quota_project_id": "qp",
            "source_credentials": {
                "type": "authorized_user", "client_id": "cid", "client_secret": "cs",
                "refresh_token": "rt", "token_uri": format!("{}/token", server.base_url)
            }
        });
        let token = source(&adc, &dir)
            .fetch_with_env(false, &no_env)
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "impersonated");
        assert_eq!(token.headers[0].1, "qp");
        let sent = requests(&server);
        assert_eq!(sent[1].headers["authorization"], "Bearer oauth-token");
        assert_eq!(sent[1].json()["lifetime"], "3600s");
        assert_eq!(
            sent[1].json()["delegates"],
            json!(["projects/-/serviceAccounts/middle@p.iam.gserviceaccount.com"])
        );

        let mut bad = adc.clone();
        bad["source_credentials"] = json!({"type": "external_account"});
        assert!(
            source(&bad, &dir)
                .fetch_with_env(false, &no_env)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn external_account_authorized_user_refreshes_with_basic_auth() {
        let server = token_server();
        let dir = TempDirGuard::new("gcp_ext_user");
        let adc = json!({
            "type": "external_account_authorized_user",
            "audience": "//iam.googleapis.com/locations/global/workforcePools/pool/providers/p",
            "refresh_token": "wf-refresh", "client_id": "id", "client_secret": "secret",
            "token_url": format!("{}/v1/token", server.base_url),
            "token_info_url": "https://sts.googleapis.com/v1/introspect"
        });
        let token = source(&adc, &dir)
            .fetch_with_env(false, &no_env)
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "sts-token");
        let sent = requests(&server);
        assert_eq!(sent[0].headers["authorization"], "Basic aWQ6c2VjcmV0");
        let body = form(&sent[0]);
        assert_eq!(body["grant_type"], "refresh_token");
        assert_eq!(body["refresh_token"], "wf-refresh");
    }

    /// A loopback EC2 metadata service (IMDSv2) and Google STS.
    fn aws_metadata_server() -> MockHttpServer {
        MockHttpServer::start(|req, _| match (req.method.as_str(), path(req)) {
            ("PUT", "/latest/api/token") => MockResp::text(200, "text/plain", "imds-session"),
            ("GET", "/latest/meta-data/placement/availability-zone") => {
                MockResp::text(200, "text/plain", "us-east-2b")
            }
            ("GET", "/latest/meta-data/iam/security-credentials") => {
                MockResp::text(200, "text/plain", "gcp-role\n")
            }
            ("GET", "/latest/meta-data/iam/security-credentials/gcp-role") => MockResp::json(
                200,
                json!({"Code": "Success", "AccessKeyId": "ASIAEXAMPLE",
                       "SecretAccessKey": "imds-secret", "Token": "imds-session-token",
                       "Expiration": "2099-01-01T00:00:00Z"}),
            ),
            ("POST", "/v1/token") => MockResp::json(
                200,
                json!({"access_token": "sts-from-aws", "expires_in": 3600}),
            ),
            _ => MockResp::json(404, json!({})),
        })
    }

    fn aws_adc(base: &str, imdsv2: bool) -> Value {
        let mut source = json!({
            "environment_id": "aws1",
            "region_url": format!("{base}/latest/meta-data/placement/availability-zone"),
            "url": format!("{base}/latest/meta-data/iam/security-credentials"),
            "regional_cred_verification_url":
                "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15"
        });
        if imdsv2 {
            source["imdsv2_session_token_url"] = json!(format!("{base}/latest/api/token"));
        }
        json!({
            "type": "external_account",
            "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/aws",
            "subject_token_type": "urn:ietf:params:aws:token-type:aws4_request",
            "token_url": format!("{base}/v1/token"),
            "credential_source": source
        })
    }

    /// The STS request a subject token describes: its JSON and its headers by key.
    fn decode_aws_subject_token(token: &str) -> (Value, Vec<(String, String)>) {
        let json = percent_encoding::percent_decode_str(token)
            .decode_utf8()
            .unwrap()
            .to_string();
        let request: Value = serde_json::from_str(&json).unwrap();
        let headers = request["headers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                (
                    h["key"].as_str().unwrap().to_string(),
                    h["value"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        (request, headers)
    }

    #[tokio::test]
    async fn aws_sourced_federation_signs_get_caller_identity_from_imdsv2() {
        let server = aws_metadata_server();
        let dir = TempDirGuard::new("gcp_aws");
        let adc = aws_adc(&server.base_url, true);
        let token = source(&adc, &dir)
            .fetch_with_env(false, &no_env)
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "sts-from-aws");

        let sent = requests(&server);
        let calls: Vec<(&str, &str)> = sent.iter().map(|r| (r.method.as_str(), path(r))).collect();
        assert_eq!(
            calls,
            [
                ("PUT", "/latest/api/token"),
                ("GET", "/latest/meta-data/placement/availability-zone"),
                ("GET", "/latest/meta-data/iam/security-credentials"),
                ("GET", "/latest/meta-data/iam/security-credentials/gcp-role"),
                ("POST", "/v1/token"),
            ],
            "one IMDSv2 session token serves every metadata request"
        );
        assert_eq!(
            sent[0].headers["x-aws-ec2-metadata-token-ttl-seconds"],
            "300"
        );
        for get in &sent[1..4] {
            assert_eq!(get.headers["x-aws-ec2-metadata-token"], "imds-session");
        }

        let sts = form(&sent[4]);
        assert_eq!(
            sts["subject_token_type"],
            "urn:ietf:params:aws:token-type:aws4_request"
        );
        assert_eq!(sts["audience"], adc["audience"].as_str().unwrap());
        let (request, headers) = decode_aws_subject_token(&sts["subject_token"]);
        assert_eq!(
            request["url"],
            "https://sts.us-east-2.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15"
        );
        assert_eq!(request["method"], "POST");
        let keys: Vec<&str> = headers.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "Authorization",
                "host",
                "x-amz-date",
                "x-amz-security-token",
                "x-goog-cloud-target-resource"
            ]
        );
        let value = |key: &str| headers.iter().find(|(k, _)| k == key).unwrap().1.clone();
        assert_eq!(value("host"), "sts.us-east-2.amazonaws.com");
        assert_eq!(value("x-amz-security-token"), "imds-session-token");
        assert_eq!(
            value("x-goog-cloud-target-resource"),
            adc["audience"].as_str().unwrap()
        );

        // The Authorization header signs exactly the listed headers with the role's keys.
        let amz_date = value("x-amz-date");
        let scope = crate::cloud_auth::aws::sigv4::SigV4Scope {
            region: "us-east-2",
            service: "sts",
        };
        let signed: Vec<(&str, &str)> = headers
            .iter()
            .filter(|(k, _)| k != "Authorization")
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let (canonical, signed_headers) = scope.canonical_request(
            "POST",
            "/",
            "Action=GetCallerIdentity&Version=2011-06-15",
            signed,
            &crate::crypto::sha256_hex(b""),
        );
        assert_eq!(
            signed_headers,
            "host;x-amz-date;x-amz-security-token;x-goog-cloud-target-resource"
        );
        let expected = scope.authorization(
            &canonical,
            &signed_headers,
            "ASIAEXAMPLE",
            &SecretString::from("imds-secret"),
            &amz_date,
        );
        assert_eq!(value("Authorization"), expected);
        assert!(expected.starts_with(&format!(
            "AWS4-HMAC-SHA256 Credential=ASIAEXAMPLE/{}/us-east-2/sts/aws4_request, ",
            &amz_date[..8]
        )));
    }

    #[tokio::test]
    async fn aws_sourced_federation_prefers_the_environment_and_checks_its_input() {
        let server = aws_metadata_server();
        let dir = TempDirGuard::new("gcp_aws_env");
        let adc = aws_adc(&server.base_url, true);
        let env = |name: &str| match name {
            "AWS_REGION" => Some("eu-west-1".to_string()),
            "AWS_ACCESS_KEY_ID" => Some("AKIDENV".to_string()),
            "AWS_SECRET_ACCESS_KEY" => Some("env-secret".to_string()),
            _ => None,
        };
        source(&adc, &dir)
            .fetch_with_env(false, &env)
            .await
            .unwrap();
        let sent = requests(&server);
        assert_eq!(
            sent.len(),
            1,
            "no metadata request when the environment has it all"
        );
        let (request, headers) = decode_aws_subject_token(&form(&sent[0])["subject_token"]);
        assert_eq!(
            request["url"],
            "https://sts.eu-west-1.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15"
        );
        assert!(headers.iter().all(|(k, _)| k != "x-amz-security-token"));
        let auth = &headers[0].1;
        assert!(auth.contains("Credential=AKIDENV/"), "{auth}");
        assert!(auth.contains("SignedHeaders=host;x-amz-date;x-goog-cloud-target-resource,"));

        // Without IMDSv2, the region and credentials come from plain IMDS requests.
        let plain = aws_adc(&server.base_url, false);
        source(&plain, &dir)
            .fetch_with_env(false, &no_env)
            .await
            .unwrap();
        let sent = requests(&server);
        assert!(sent[1..].iter().all(|r| r.method != "PUT"));
        assert!(
            sent[1..]
                .iter()
                .all(|r| !r.headers.contains_key("x-aws-ec2-metadata-token"))
        );

        let mut wrong_version = adc.clone();
        wrong_version["credential_source"]["environment_id"] = json!("aws2");
        let err = source(&wrong_version, &dir)
            .fetch_with_env(false, &env)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("upgrade"), "{err}");

        let mut off_host = adc.clone();
        off_host["credential_source"]["url"] =
            json!("http://169.254.169.253/latest/meta-data/iam/security-credentials");
        let region_only = |name: &str| (name == "AWS_REGION").then(|| "us-east-1".to_string());
        let err = source(&off_host, &dir)
            .fetch_with_env(false, &region_only)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("169.254.169.254"), "{err}");

        let mut plain_http = adc.clone();
        plain_http["credential_source"]["regional_cred_verification_url"] =
            json!("http://sts.{region}.amazonaws.com");
        assert!(
            source(&plain_http, &dir)
                .fetch_with_env(false, &env)
                .await
                .is_err()
        );
    }

    /// A token endpoint that rotates the refresh token on every refresh: `rotated-1`,
    /// `rotated-2`, ...
    fn rotating_server() -> MockHttpServer {
        MockHttpServer::start(|_, n| {
            MockResp::json(
                200,
                json!({"access_token": format!("access-{n}"), "expires_in": 3600,
                       "refresh_token": format!("rotated-{}", n + 1)}),
            )
        })
    }

    #[tokio::test]
    async fn a_rotated_refresh_token_replaces_the_files_in_memory() {
        let server = rotating_server();
        let dir = TempDirGuard::new("gcp_rotate");
        let workforce = json!({
            "type": "external_account_authorized_user",
            "audience": "//iam.googleapis.com/locations/global/workforcePools/pool/providers/p",
            "refresh_token": "file-refresh", "client_id": "id", "client_secret": "secret",
            "token_url": format!("{}/v1/oauthtoken", server.base_url)
        });
        let src = source(&workforce, &dir);
        for _ in 0..3 {
            src.fetch_with_env(true, &no_env).await.unwrap();
        }
        let sent: Vec<String> = requests(&server)
            .iter()
            .map(|r| form(r)["refresh_token"].clone())
            .collect();
        assert_eq!(sent, ["file-refresh", "rotated-1", "rotated-2"]);
        let on_disk: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("adc.json")).unwrap()).unwrap();
        assert_eq!(
            on_disk["refresh_token"], "file-refresh",
            "the credentials file is never rewritten"
        );

        // A new sign-in writes a new refresh token to the file, which is used as is.
        let mut signed_in = workforce.clone();
        signed_in["refresh_token"] = json!("new-sign-in");
        std::fs::write(
            dir.path().join("adc.json"),
            serde_json::to_vec(&signed_in).unwrap(),
        )
        .unwrap();
        src.fetch_with_env(true, &no_env).await.unwrap();
        assert_eq!(form(&requests(&server)[3])["refresh_token"], "new-sign-in");

        // A source starts from the file's token: rotations are not shared between sources.
        let fresh = source(&workforce, &dir);
        fresh.fetch_with_env(true, &no_env).await.unwrap();
        assert_eq!(form(&requests(&server)[4])["refresh_token"], "file-refresh");

        // `authorized_user` files follow the same rule, as google-auth does.
        let user_server = rotating_server();
        let user = json!({
            "type": "authorized_user", "client_id": "cid", "client_secret": "cs",
            "refresh_token": "user-refresh", "token_uri": format!("{}/token", user_server.base_url)
        });
        let user_dir = TempDirGuard::new("gcp_rotate_user");
        let src = source(&user, &user_dir);
        src.fetch_with_env(true, &no_env).await.unwrap();
        src.fetch_with_env(true, &no_env).await.unwrap();
        let sent: Vec<String> = requests(&user_server)
            .iter()
            .map(|r| form(r)["refresh_token"].clone())
            .collect();
        assert_eq!(sent, ["user-refresh", "rotated-1"]);
    }

    #[tokio::test]
    async fn google_token_endpoints_stay_pinned_to_google_hosts() {
        let dir = TempDirGuard::new("gcp_pinned");
        let adc = json!({
            "type": "external_account", "audience": "a",
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "token_url": "https://sts.evil.example/v1/token",
            "credential_source": {"file": dir.path().join("subject")}
        });
        std::fs::write(dir.path().join("subject"), "subject").unwrap();
        let mut src = source(&adc, &dir);
        src.loopback_endpoints = false;
        let err = src.fetch_with_env(false, &no_env).await.unwrap_err();
        assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    }

    #[tokio::test]
    async fn an_unreadable_google_application_credentials_is_an_error() {
        let metadata = MockHttpServer::start(|_, _| {
            MockResp::json(200, json!({"access_token": "metadata", "expires_in": 100}))
        });
        let dir = TempDirGuard::new("gcp_gac");
        let missing = dir.path().join("missing.json").display().to_string();
        let env =
            move |name: &str| (name == "GOOGLE_APPLICATION_CREDENTIALS").then(|| missing.clone());
        let src = GcpAdcTokenSource::new(super::super::dummy_transport())
            .with_metadata_url(format!("{}/token", metadata.base_url));
        let err = src.fetch_with_env(false, &env).await.unwrap_err();
        assert!(
            err.to_string().contains("GOOGLE_APPLICATION_CREDENTIALS"),
            "{err}"
        );
        assert!(metadata.requests.lock().unwrap().is_empty());

        // With no variable and no gcloud file, the metadata server answers.
        let token = src.fetch_with_env(false, &no_env).await.unwrap();
        assert_eq!(token.token.expose_secret(), "metadata");
        assert_eq!(token.expires_in, Some(Duration::from_secs(100)));
    }

    #[tokio::test]
    async fn a_rejected_static_access_token_falls_back_to_the_other_sources() {
        let server = token_server();
        let dir = TempDirGuard::new("gcp_static_token");
        let adc = json!({
            "type": "authorized_user", "client_id": "cid", "client_secret": "cs",
            "refresh_token": "rt", "token_uri": format!("{}/token", server.base_url)
        });
        let env = |name: &str| (name == "GOOGLE_OAUTH_ACCESS_TOKEN").then(|| "static-token".into());
        let src = source(&adc, &dir);
        let first = src.fetch_with_env(false, &env).await.unwrap();
        assert_eq!(first.token.expose_secret(), "static-token");
        assert!(requests(&server).is_empty());

        // Google answered 401: the signer forces a refresh, which uses the ADC file ...
        let refreshed = src.fetch_with_env(true, &env).await.unwrap();
        assert_eq!(refreshed.token.expose_secret(), "oauth-token");
        // ... and later fetches no longer return the rejected static token.
        let later = src.fetch_with_env(false, &env).await.unwrap();
        assert_eq!(later.token.expose_secret(), "oauth-token");
        // A new value in the variable is tried again.
        let renewed =
            |name: &str| (name == "GOOGLE_OAUTH_ACCESS_TOKEN").then(|| "new-token".into());
        let token = src.fetch_with_env(false, &renewed).await.unwrap();
        assert_eq!(token.token.expose_secret(), "new-token");
    }

    #[tokio::test]
    async fn a_rejected_static_access_token_with_no_other_source_says_so() {
        let src = GcpAdcTokenSource::new(super::super::dummy_transport())
            .with_adc_path("/nonexistent/adc.json");
        let env = |name: &str| (name == "GOOGLE_OAUTH_ACCESS_TOKEN").then(|| "static-token".into());
        let err = src.fetch_with_env(true, &env).await.unwrap_err();
        assert!(matches!(err, LlmError::AuthExpired { .. }), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains("GOOGLE_OAUTH_ACCESS_TOKEN was rejected"),
            "{message}"
        );
        assert!(
            message.contains("GOOGLE_APPLICATION_CREDENTIALS"),
            "{message}"
        );
        assert!(!message.contains("static-token"), "{message}");
    }

    #[test]
    fn the_gcloud_file_follows_cloudsdk_config_and_the_platform() {
        let env = |name: &str| (name == "CLOUDSDK_CONFIG").then(|| "/cfg".to_string());
        assert_eq!(
            well_known_adc_path(&env).unwrap(),
            std::path::Path::new("/cfg/application_default_credentials.json")
        );
        let env = |name: &str| match name {
            "HOME" => Some("/home/u".to_string()),
            "APPDATA" => Some("C:\\Users\\u\\AppData\\Roaming".to_string()),
            _ => None,
        };
        let expected = if cfg!(windows) {
            std::path::Path::new("C:\\Users\\u\\AppData\\Roaming")
                .join("gcloud")
                .join("application_default_credentials.json")
        } else {
            std::path::PathBuf::from("/home/u/.config/gcloud/application_default_credentials.json")
        };
        assert_eq!(well_known_adc_path(&env).unwrap(), expected);
    }
}

#[cfg(feature = "azure-auth")]
mod azure {
    use super::*;
    use crate::cloud_auth::AzureEntraTokenSource;

    fn entra_server() -> MockHttpServer {
        MockHttpServer::start(|req, _| {
            if req.target.contains("/oauth2/v2.0/token") {
                MockResp::json(200, json!({"access_token": "entra", "expires_in": 3599}))
            } else if path(req) == "/metadata/identity/oauth2/token" {
                MockResp::json(
                    200,
                    json!({"access_token": "imds", "expires_in": "3599",
                                           "expires_on": "1", "resource": "r"}),
                )
            } else {
                let on = (crate::cloud_auth::now_epoch_secs() + 900).to_string();
                MockResp::json(
                    200,
                    json!({"access_token": "app-service", "expires_on": on}),
                )
            }
        })
    }

    fn loopback(
        mut source: AzureEntraTokenSource,
        server: &MockHttpServer,
    ) -> AzureEntraTokenSource {
        source.loopback_endpoints = true;
        source.with_authority_host(&server.base_url)
    }

    #[tokio::test]
    async fn client_secret_uses_the_configured_authority_and_scope() {
        let server = entra_server();
        let source = loopback(
            AzureEntraTokenSource::new(super::super::dummy_transport(), "tenant-1", "cid", "cs")
                .with_scope(AzureEntraTokenSource::AI_FOUNDRY_SCOPE),
            &server,
        );
        let token = source.fetch_with_env(true, &no_env).await.unwrap();
        assert_eq!(token.token.expose_secret(), "entra");
        assert_eq!(token.expires_in, Some(Duration::from_secs(3599)));
        let sent = server.requests.lock().unwrap()[0].clone();
        assert_eq!(sent.target, "/tenant-1/oauth2/v2.0/token");
        let body = form(&sent);
        assert_eq!(body["scope"], "https://ai.azure.com/.default");
        assert_eq!(body["client_secret"], "cs");

        let plain = AzureEntraTokenSource::new(super::super::dummy_transport(), "t", "c", "s")
            .with_authority_host(&server.base_url);
        assert!(plain.fetch_with_env(true, &no_env).await.is_err());
        let bad_tenant = loopback(
            AzureEntraTokenSource::new(super::super::dummy_transport(), "t/../x", "c", "s"),
            &server,
        );
        assert!(bad_tenant.fetch_with_env(true, &no_env).await.is_err());
    }

    #[tokio::test]
    async fn workload_identity_asserts_the_current_federated_token() {
        let server = entra_server();
        let dir = TempDirGuard::new("azure_wi");
        let file = dir.path().join("token");
        std::fs::write(&file, "kube-jwt-1\n").unwrap();
        let source = loopback(
            AzureEntraTokenSource::workload_identity(
                super::super::dummy_transport(),
                "tenant",
                "cid",
                &file,
            ),
            &server,
        );
        source.fetch_with_env(true, &no_env).await.unwrap();
        std::fs::write(&file, "kube-jwt-2").unwrap();
        source.fetch_with_env(true, &no_env).await.unwrap();
        let sent = server.requests.lock().unwrap().clone();
        let (first, second) = (form(&sent[0]), form(&sent[1]));
        assert_eq!(
            first["client_assertion_type"],
            "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
        );
        assert_eq!(first["client_assertion"], "kube-jwt-1");
        assert_eq!(second["client_assertion"], "kube-jwt-2");
        assert_eq!(first["client_id"], "cid");
        assert!(!first.contains_key("client_secret"));
    }

    #[tokio::test]
    async fn managed_identity_uses_imds_or_the_app_service_endpoint() {
        let server = entra_server();
        let source = AzureEntraTokenSource::managed_identity(super::super::dummy_transport())
            .with_scope(AzureEntraTokenSource::AI_FOUNDRY_SCOPE)
            .with_managed_identity_client_id("user-assigned")
            .with_imds_url(format!(
                "{}/metadata/identity/oauth2/token",
                server.base_url
            ));
        let token = source.fetch_with_env(true, &no_env).await.unwrap();
        assert_eq!(token.token.expose_secret(), "imds");
        assert_eq!(token.expires_in, Some(Duration::from_secs(3599)));
        let imds = server.requests.lock().unwrap()[0].clone();
        assert_eq!(imds.headers["metadata"], "true");
        let q = query(&imds);
        assert_eq!(q["api-version"], "2019-08-18");
        assert_eq!(q["resource"], "https://ai.azure.com");
        assert_eq!(q["client_id"], "user-assigned");

        let endpoint = format!("{}/msi/token", server.base_url);
        let env = move |name: &str| match name {
            "IDENTITY_ENDPOINT" => Some(endpoint.clone()),
            "IDENTITY_HEADER" => Some("rotating-secret".to_string()),
            _ => None,
        };
        let token = source.fetch_with_env(true, &env).await.unwrap();
        assert_eq!(token.token.expose_secret(), "app-service");
        let lifetime = token.expires_in.unwrap();
        assert!(lifetime <= Duration::from_secs(900) && lifetime >= Duration::from_secs(890));
        let app = server.requests.lock().unwrap()[1].clone();
        assert_eq!(path(&app), "/msi/token");
        assert_eq!(app.headers["x-identity-header"], "rotating-secret");
        assert_eq!(query(&app)["api-version"], "2019-08-01");

        let arc =
            |name: &str| (name == "IDENTITY_ENDPOINT").then(|| "http://localhost:40342/x".into());
        assert!(source.fetch_with_env(true, &arc).await.is_err());
        let remote = AzureEntraTokenSource::managed_identity(super::super::dummy_transport())
            .with_imds_url("http://169.254.169.99/metadata/identity/oauth2/token");
        assert!(matches!(
            remote.fetch_with_env(true, &no_env).await.unwrap_err(),
            LlmError::InvalidRequest { .. }
        ));
    }

    /// A loopback Azure Arc agent: a request without `Authorization` gets the `401` challenge
    /// naming `realm`; one with `Authorization: Basic <key>` gets a token that echoes any
    /// `client_id` when `echo` is set.
    fn arc_agent(realm: String, echo: bool) -> MockHttpServer {
        MockHttpServer::start(move |req, _| {
            if !req.headers.contains_key("authorization") {
                let mut resp = MockResp::json(401, json!({"error": "unauthorized"}));
                resp.headers
                    .push(("www-authenticate".into(), format!("Basic realm={realm}")));
                return resp;
            }
            let mut body = json!({"access_token": "arc-token", "expires_in": "3599",
                                  "expires_on": "1", "token_type": "Bearer"});
            if echo && let Some(id) = query(req).get("client_id") {
                body["client_id"] = json!(id);
            }
            MockResp::json(200, body)
        })
    }

    fn arc_env(server: &MockHttpServer) -> impl Fn(&str) -> Option<String> + Sync + use<> {
        let base = server.base_url.clone();
        move |name: &str| match name {
            "IDENTITY_ENDPOINT" => Some(format!("{base}/metadata/identity/oauth2/token")),
            "IMDS_ENDPOINT" => Some(base.clone()),
            _ => None,
        }
    }

    fn arc_source(key_dir: &std::path::Path) -> AzureEntraTokenSource {
        let mut source = AzureEntraTokenSource::managed_identity(super::super::dummy_transport());
        source.arc_key_dir = Some(key_dir.to_path_buf());
        source
    }

    #[tokio::test]
    async fn azure_arc_answers_the_key_file_challenge() {
        let dir = TempDirGuard::new("azure_arc");
        let key_dir = dir.path().join("tokens");
        std::fs::create_dir(&key_dir).unwrap();
        let key_file = key_dir.join("challenge-1.key");
        std::fs::write(&key_file, "arc-secret-key").unwrap();
        let server = arc_agent(key_file.display().to_string(), false);
        let token = arc_source(&key_dir)
            .fetch_with_env(true, &arc_env(&server))
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "arc-token");
        assert_eq!(token.expires_in, Some(Duration::from_secs(3599)));
        let sent = server.requests.lock().unwrap().clone();
        assert_eq!(sent.len(), 2);
        for req in &sent {
            assert_eq!(path(req), "/metadata/identity/oauth2/token");
            assert_eq!(req.headers["metadata"], "true");
            let q = query(req);
            assert_eq!(q["api-version"], "2020-06-01");
            assert_eq!(q["resource"], "https://cognitiveservices.azure.com");
        }
        assert!(!sent[0].headers.contains_key("authorization"));
        assert_eq!(sent[1].headers["authorization"], "Basic arc-secret-key");
    }

    #[tokio::test]
    async fn azure_arc_confirms_a_user_assigned_identity() {
        let dir = TempDirGuard::new("azure_arc_uami");
        let key_file = dir.path().join("k.key");
        std::fs::write(&key_file, "key").unwrap();
        let realm = key_file.display().to_string();

        let echoing = arc_agent(realm.clone(), true);
        let source = arc_source(dir.path()).with_managed_identity_client_id("uami-client");
        let token = source
            .fetch_with_env(true, &arc_env(&echoing))
            .await
            .unwrap();
        assert_eq!(token.token.expose_secret(), "arc-token");
        assert_eq!(
            query(&echoing.requests.lock().unwrap()[1])["client_id"],
            "uami-client"
        );

        // An agent that ignores client_id returns the system identity's token: refused.
        let ignoring = arc_agent(realm, false);
        let err = source
            .fetch_with_env(true, &arc_env(&ignoring))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("did not confirm"), "{err}");
    }

    #[tokio::test]
    async fn azure_arc_refuses_key_files_outside_the_agent_directory() {
        let dir = TempDirGuard::new("azure_arc_bad");
        let key_dir = dir.path().join("tokens");
        std::fs::create_dir(&key_dir).unwrap();
        let outside = dir.path().join("outside.key");
        std::fs::write(&outside, "stolen").unwrap();
        let wrong_ext = key_dir.join("challenge.txt");
        std::fs::write(&wrong_ext, "key").unwrap();
        let large = key_dir.join("large.key");
        std::fs::write(&large, "k".repeat(4097)).unwrap();
        let exact = key_dir.join("exact.key");
        std::fs::write(&exact, "k".repeat(4096)).unwrap();
        let nested_dir = key_dir.join("nested");
        std::fs::create_dir(&nested_dir).unwrap();
        let nested = nested_dir.join("n.key");
        std::fs::write(&nested, "key").unwrap();
        let mut realms = vec![
            outside.display().to_string(),
            wrong_ext.display().to_string(),
            large.display().to_string(),
            nested.display().to_string(),
            format!("{}/../outside.key", key_dir.display()),
            key_dir.join("missing.key").display().to_string(),
        ];
        #[cfg(unix)]
        {
            let link = key_dir.join("link.key");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            realms.push(link.display().to_string());
        }
        for realm in realms {
            let server = arc_agent(realm.clone(), false);
            let err = arc_source(&key_dir)
                .fetch_with_env(true, &arc_env(&server))
                .await
                .unwrap_err();
            assert!(err.to_string().contains("refused"), "{realm}: {err}");
            assert_eq!(
                server.requests.lock().unwrap().len(),
                1,
                "no key is sent for {realm}"
            );
        }
        let server = arc_agent(exact.display().to_string(), false);
        arc_source(&key_dir)
            .fetch_with_env(true, &arc_env(&server))
            .await
            .unwrap();

        // A challenge in another scheme, and an agent endpoint that is not loopback.
        let bearer = MockHttpServer::start(move |_, _| {
            let mut resp = MockResp::json(401, json!({}));
            resp.headers
                .push(("www-authenticate".into(), "Bearer realm=x.key".into()));
            resp
        });
        let err = arc_source(&key_dir)
            .fetch_with_env(true, &arc_env(&bearer))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Basic realm"), "{err}");
        let remote = |name: &str| match name {
            "IDENTITY_ENDPOINT" => {
                Some("https://arc.example/metadata/identity/oauth2/token".into())
            }
            "IMDS_ENDPOINT" => Some("https://arc.example".into()),
            _ => None,
        };
        assert!(matches!(
            arc_source(&key_dir)
                .fetch_with_env(true, &remote)
                .await
                .unwrap_err(),
            LlmError::InvalidRequest { .. }
        ));
    }

    /// `openssl x509 -in sf_test_cert.pem -noout -fingerprint -sha1`.
    const SF_THUMBPRINT: &str = "9B:94:11:FA:B7:E9:C1:C6:44:72:24:7B:74:27:51:D7:A8:80:D2:E4";

    /// A loopback HTTPS server with the self-signed test certificate, answering every request
    /// with a token and recording the request heads it read.
    struct TlsServer {
        base_url: String,
        heads: Arc<std::sync::Mutex<Vec<String>>>,
        stop: Arc<std::sync::atomic::AtomicBool>,
    }

    impl TlsServer {
        fn start() -> Self {
            use rustls::pki_types::pem::PemObject;
            use rustls::pki_types::{CertificateDer, PrivateKeyDer};
            use std::io::{Read, Write};
            let config = rustls::ServerConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(
                vec![CertificateDer::from_pem_file("src/tests/fixtures/sf_test_cert.pem").unwrap()],
                PrivateKeyDer::from_pem_file("src/tests/fixtures/sf_test_key.pem").unwrap(),
            )
            .unwrap();
            let config = Arc::new(config);
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let base_url = format!("https://{}", listener.local_addr().unwrap());
            let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (heads_bg, stop_bg) = (heads.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop_bg.load(Ordering::SeqCst) {
                    let Ok((tcp, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    let _ = tcp.set_nonblocking(false);
                    let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
                    let conn = rustls::ServerConnection::new(config.clone()).unwrap();
                    let mut tls = rustls::StreamOwned::new(conn, tcp);
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        match tls.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    }
                    if buf.is_empty() {
                        continue; // The client refused the certificate.
                    }
                    heads_bg
                        .lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(&buf).into_owned());
                    let body = r#"{"access_token":"sf-token","expires_on":"4102444800","token_type":"Bearer"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = tls.write_all(resp.as_bytes());
                    tls.conn.send_close_notify();
                    let _ = tls.flush();
                }
            });
            Self {
                base_url,
                heads,
                stop,
            }
        }
    }

    impl Drop for TlsServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
        }
    }

    fn sf_env(
        endpoint: String,
        thumbprint: &'static str,
    ) -> impl Fn(&str) -> Option<String> + Sync {
        move |name: &str| match name {
            "IDENTITY_ENDPOINT" => Some(endpoint.clone()),
            "IDENTITY_HEADER" => Some("sf-secret".to_string()),
            "IDENTITY_SERVER_THUMBPRINT" => Some(thumbprint.to_string()),
            _ => None,
        }
    }

    #[tokio::test]
    async fn service_fabric_pins_the_server_certificate_by_thumbprint() {
        // Cargo creates Cargo.toml.orig in the published archive, which excludes the
        // PEM fixtures. A missing fixture in a repository checkout must still fail.
        if std::path::Path::new("Cargo.toml.orig").is_file() {
            return;
        }
        let server = TlsServer::start();
        let endpoint = format!("{}/metadata/identity/oauth2/token", server.base_url);
        let source = AzureEntraTokenSource::managed_identity(super::super::dummy_transport());

        // The thumbprint as Windows prints it: lower case, no separators.
        let lower = SF_THUMBPRINT.replace(':', "").to_ascii_lowercase();
        let lower: &'static str = Box::leak(lower.into_boxed_str());
        for thumbprint in [SF_THUMBPRINT, lower] {
            let token = source
                .fetch_with_env(true, &sf_env(endpoint.clone(), thumbprint))
                .await
                .unwrap();
            assert_eq!(token.token.expose_secret(), "sf-token");
        }
        let heads = server.heads.lock().unwrap().clone();
        assert_eq!(heads.len(), 2);
        let head = heads[0].to_ascii_lowercase();
        assert!(
            head.starts_with("get /metadata/identity/oauth2/token?api-version=2019-07-01-preview&resource=https%3a%2f%2fcognitiveservices.azure.com "),
            "{head}"
        );
        assert!(head.contains("\r\nsecret: sf-secret\r\n"), "{head}");
        assert!(!head.contains("x-identity-header"), "{head}");

        // Any other certificate is refused before a request is sent.
        let other = "00:94:11:FA:B7:E9:C1:C6:44:72:24:7B:74:27:51:D7:A8:80:D2:E4";
        let err = source
            .fetch_with_env(true, &sf_env(endpoint.clone(), other))
            .await
            .unwrap_err();
        assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
        assert_eq!(server.heads.lock().unwrap().len(), 2);

        // A user-assigned identity, plain http, or a malformed thumbprint fail too.
        let uami = AzureEntraTokenSource::managed_identity(super::super::dummy_transport())
            .with_managed_identity_client_id("uami");
        assert!(matches!(
            uami.fetch_with_env(true, &sf_env(endpoint.clone(), SF_THUMBPRINT))
                .await
                .unwrap_err(),
            LlmError::InvalidRequest { .. }
        ));
        let http = endpoint.replace("https://", "http://");
        assert!(
            source
                .fetch_with_env(true, &sf_env(http, SF_THUMBPRINT))
                .await
                .is_err()
        );
        assert!(
            source
                .fetch_with_env(true, &sf_env(endpoint, "not-a-thumbprint"))
                .await
                .is_err()
        );
        assert_eq!(server.heads.lock().unwrap().len(), 2);
    }
}

#[cfg(feature = "aws-auth")]
mod aws {
    use super::*;
    use crate::cloud_auth::aws::imds::fetch_container_credentials_with;

    #[tokio::test]
    async fn the_container_token_file_wins_and_is_read_on_every_fetch() {
        let server = MockHttpServer::start(|_, _| {
            MockResp::json(
                200,
                json!({"AccessKeyId": "AKID", "SecretAccessKey": "secret", "Token": "session",
                       "Expiration": "2099-01-01T00:00:00Z"}),
            )
        });
        let dir = TempDirGuard::new("aws_container");
        let file = dir.path().join("token");
        std::fs::write(&file, "from-file-1\n").unwrap();
        let uri = format!("{}/v1/credentials", server.base_url);
        let file_path = file.display().to_string();
        let env = move |name: &str| match name {
            "AWS_CONTAINER_CREDENTIALS_FULL_URI" => Some(uri.clone()),
            "AWS_CONTAINER_AUTHORIZATION_TOKEN" => Some("from-env".to_string()),
            "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE" => Some(file_path.clone()),
            _ => None,
        };
        let (creds, expiry) = fetch_container_credentials_with(&env)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(creds.access_key_id, "AKID");
        assert!(expiry.is_some());
        std::fs::write(&file, "from-file-2").unwrap();
        fetch_container_credentials_with(&env)
            .await
            .unwrap()
            .unwrap();
        let sent = server.requests.lock().unwrap().clone();
        assert_eq!(sent[0].headers["authorization"], "from-file-1");
        assert_eq!(sent[1].headers["authorization"], "from-file-2");

        let uri = format!("{}/v1/credentials", server.base_url);
        let env_only = move |name: &str| match name {
            "AWS_CONTAINER_CREDENTIALS_FULL_URI" => Some(uri.clone()),
            "AWS_CONTAINER_AUTHORIZATION_TOKEN" => Some("from-env".to_string()),
            _ => None,
        };
        fetch_container_credentials_with(&env_only)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            server.requests.lock().unwrap()[2].headers["authorization"],
            "from-env"
        );
        assert!(
            fetch_container_credentials_with(&no_env)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn plain_http_container_uris_are_limited_to_the_known_addresses() {
        let env = |name: &str| {
            (name == "AWS_CONTAINER_CREDENTIALS_FULL_URI")
                .then(|| "http://10.0.0.5/v1/credentials".to_string())
        };
        assert!(matches!(
            fetch_container_credentials_with(&env).await.unwrap_err(),
            LlmError::InvalidRequest { .. }
        ));
    }
}
