use super::common::{MockHttpServer, MockResp, TempDirGuard};
use super::dummy_transport;
use crate::Provider;
use crate::auth::{BearerAuthSigner, NoAuthSigner, TokenSource};
use crate::catalog::Catalog;
use crate::cloud_auth::aws::config::{aws_sso_cache_key, parse_aws_config_ini};
use crate::cloud_auth::aws::imds::parse_container_credentials_json;
use crate::cloud_auth::aws::process::parse_shell_words;
use crate::cloud_auth::aws::sts::parse_sts_credentials_xml;
use crate::cloud_auth::gcp::parse_authorized_user_adc;
use crate::cloud_auth::{
    AwsCredentials, AwsCredentialsProvider, AwsSigV4Signer, AzureEntraTokenSource,
    DefaultAwsCredentials, GcsBlobStager, S3BlobStager, StaticAwsCredentials,
    parse_oauth_token_response,
};
use crate::crypto::{hex_encode, hmac_sha256, sha256_hex};
use crate::protocols::BedrockConverseAdapter;
use crate::protocols::VertexAdapter;
use crate::time::{format_rfc3339_utc, parse_rfc3339_epoch_secs};
use crate::transport::classify_http_error;
use crate::transport::{HttpTransport, TransportConfig};
use crate::{Client, EndpointEntry, ProviderPlugin};
use bytes::Bytes;
use connectllm_core::{
    AuthSigner, BlobStager, BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest,
    ChatResponse, ContentBlock, DegradationPolicy, EmbeddingModel, EmbeddingRequest, EmbeddingTask,
    FinishReason, LlmError, MediaKind, MediaSource, Message, ModelCapabilities, RerankModel,
    RerankRequest, ResponseMeta, Role, SecretString, StreamEvent, TokenCountModel,
    TokenCountRequest, TrustedHostPolicy, WireProtocol,
};
use http::{HeaderMap, HeaderValue, Method, StatusCode};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[test]
fn aws_config_ini_sso_session_and_cache_key_parsing() {
    let ini = r#"
[default]
region = us-west-2

[profile corp-dev]
sso_session = corp-sso
sso_account_id = 123456789012
sso_role_name = BedrockDeveloper
region = us-east-1

[sso-session corp-sso]
sso_start_url = https://my-org.awsapps.com/start
sso_region = us-east-1
sso_registration_scopes = sso:account:access

[profile assumed]
source_profile = base
role_arn = arn:aws:iam::999999999999:role/CrossAccount
external_id = ext-42
credential_process = /usr/local/bin/aws-vault exec dev --json
"#;
    let cfg = parse_aws_config_ini(ini);
    assert_eq!(cfg.profiles["default"].region.as_deref(), Some("us-west-2"));
    let dev = &cfg.profiles["corp-dev"];
    assert_eq!(dev.sso_session.as_deref(), Some("corp-sso"));
    assert_eq!(dev.sso_account_id.as_deref(), Some("123456789012"));
    assert_eq!(dev.sso_role_name.as_deref(), Some("BedrockDeveloper"));
    let sess = &cfg.sso_sessions["corp-sso"];
    assert_eq!(sess.start_url, "https://my-org.awsapps.com/start");
    assert_eq!(sess.region, "us-east-1");
    assert_eq!(
        cfg.profiles["assumed"].external_id.as_deref(),
        Some("ext-42")
    );

    assert_eq!(
        aws_sso_cache_key(Some("corp-sso"), "https://ignored"),
        crate::crypto::sha1_hex(b"corp-sso")
    );
    assert_eq!(
        aws_sso_cache_key(None, "https://my-org.awsapps.com/start"),
        crate::crypto::sha1_hex(b"https://my-org.awsapps.com/start")
    );
}

#[tokio::test]
async fn aws_sso_fetches_role_credentials_and_caches_until_forced_refresh() {
    let dir = TempDirGuard::new("sso_happy");
    let config_path = dir.path().join("config");
    let cache_dir = dir.path().join("sso_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    std::fs::write(
        &config_path,
        r#"
[profile dev-sso]
sso_session = corp
sso_account_id = 111122223333
sso_role_name = BedrockAccess
region = us-east-1

[sso-session corp]
sso_start_url = https://corp.awsapps.com/start
sso_region = us-east-1
"#,
    )
    .unwrap();

    let key = aws_sso_cache_key(Some("corp"), "https://corp.awsapps.com/start");
    let future_exp = format_rfc3339_utc(now_secs() + 3600);
    std::fs::write(
        cache_dir.join(format!("{key}.json")),
        serde_json::to_vec(&json!({
            "startUrl": "https://corp.awsapps.com/start",
            "region": "us-east-1",
            "accessToken": "sso-tok-initial",
            "expiresAt": future_exp,
        }))
        .unwrap(),
    )
    .unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = calls.clone();
    let srv = MockHttpServer::start(move |req, _| {
        let n = calls_srv.fetch_add(1, Ordering::SeqCst) + 1;
        assert_eq!(req.method, "GET");
        assert!(req.target.starts_with("/federation/credentials?"));
        assert!(req.target.contains("account_id=111122223333"));
        assert!(req.target.contains("role_name=BedrockAccess"));
        assert_eq!(
            req.headers
                .get("x-amz-sso_bearer_token")
                .map(String::as_str),
            Some("sso-tok-initial")
        );
        MockResp::json(
            200,
            json!({
                "roleCredentials": {
                    "accessKeyId": format!("ASIASSO{n}"),
                    "secretAccessKey": "sso-secret-key",
                    "sessionToken": "sso-session-tok",
                    "expiration": (now_secs() + 3600) * 1000
                }
            }),
        )
    });

    let provider = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("dev-sso")
        .with_config_path(&config_path)
        .with_sso_cache_dir(&cache_dir)
        .with_sso_portal_base_url(&srv.base_url);

    let c1 = provider.credentials(false).await.unwrap();
    assert_eq!(c1.access_key_id, "ASIASSO1");
    assert_eq!(
        c1.session_token.as_ref().unwrap().expose_secret(),
        "sso-session-tok"
    );

    // Cached hit does not hit the portal again
    let c2 = provider.credentials(false).await.unwrap();
    assert_eq!(c2.access_key_id, "ASIASSO1");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Forced refresh hits the portal again
    let c3 = provider.credentials(true).await.unwrap();
    assert_eq!(c3.access_key_id, "ASIASSO2");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn aws_forced_refresh_does_not_block_readers_of_a_valid_cached_entry() {
    let dir = TempDirGuard::new("sso_nonblocking");
    let config_path = dir.path().join("config");
    let cache_dir = dir.path().join("sso_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    std::fs::write(
        &config_path,
        "[profile dev-sso]\nsso_session = corp\nsso_account_id = 111122223333\nsso_role_name = R\nregion = us-east-1\n\n[sso-session corp]\nsso_start_url = https://corp.awsapps.com/start\nsso_region = us-east-1\n",
    )
    .unwrap();
    let key = aws_sso_cache_key(Some("corp"), "https://corp.awsapps.com/start");
    std::fs::write(
        cache_dir.join(format!("{key}.json")),
        serde_json::to_vec(&json!({
            "startUrl": "https://corp.awsapps.com/start",
            "region": "us-east-1",
            "accessToken": "sso-tok",
            "expiresAt": format_rfc3339_utc(now_secs() + 3600),
        }))
        .unwrap(),
    )
    .unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = calls.clone();
    let srv = MockHttpServer::start(move |_, _| {
        let n = calls_srv.fetch_add(1, Ordering::SeqCst) + 1;
        if n == 2 {
            std::thread::sleep(std::time::Duration::from_millis(1500));
        }
        MockResp::json(
            200,
            json!({"roleCredentials": {
                "accessKeyId": format!("ASIASSO{n}"),
                "secretAccessKey": "k",
                "sessionToken": "t",
                "expiration": (now_secs() + 3600) * 1000
            }}),
        )
    });
    let provider = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("dev-sso")
        .with_config_path(&config_path)
        .with_sso_cache_dir(&cache_dir)
        .with_sso_portal_base_url(&srv.base_url);
    assert_eq!(
        provider.credentials(false).await.unwrap().access_key_id,
        "ASIASSO1"
    );

    let refresher = provider.clone();
    let slow = tokio::spawn(async move { refresher.credentials(true).await });
    while calls.load(Ordering::SeqCst) < 2 {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let during = tokio::time::timeout(
        std::time::Duration::from_millis(500),
        provider.credentials(false),
    )
    .await
    .expect("a reader of a valid cached entry waited for the refresh")
    .unwrap();
    assert_eq!(during.access_key_id, "ASIASSO1");
    assert_eq!(slow.await.unwrap().unwrap().access_key_id, "ASIASSO2");
    assert_eq!(
        provider.credentials(false).await.unwrap().access_key_id,
        "ASIASSO2"
    );
}

#[tokio::test]
async fn aws_sso_oidc_refreshes_expired_token_and_updates_cache_file() {
    let dir = TempDirGuard::new("sso_refresh");
    let config_path = dir.path().join("config");
    let cache_dir = dir.path().join("sso_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    std::fs::write(
        &config_path,
        r#"
[profile legacy-sso]
sso_start_url = https://legacy.awsapps.com/start
sso_region = us-west-2
sso_account_id = 222233334444
sso_role_name = Admin
"#,
    )
    .unwrap();

    let key = aws_sso_cache_key(None, "https://legacy.awsapps.com/start");
    let cache_file = cache_dir.join(format!("{key}.json"));
    std::fs::write(
        &cache_file,
        serde_json::to_vec(&json!({
            "startUrl": "https://legacy.awsapps.com/start",
            "region": "us-west-2",
            "accessToken": "expired-tok",
            "refreshToken": "rt-old",
            "clientId": "cid-1",
            "clientSecret": "csec-1",
            "expiresAt": "2020-01-01T00:00:00Z"
        }))
        .unwrap(),
    )
    .unwrap();

    let oidc_srv = MockHttpServer::start(|req, _| {
        assert_eq!(req.method, "POST");
        assert_eq!(req.target, "/token");
        let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(body["grantType"], "refresh_token");
        assert_eq!(body["refreshToken"], "rt-old");
        assert_eq!(body["clientId"], "cid-1");
        MockResp::json(
            200,
            json!({
                "accessToken": "sso-tok-refreshed",
                "expiresIn": 28800,
                "refreshToken": "rt-rotated"
            }),
        )
    });

    let portal_srv = MockHttpServer::start(|req, _| {
        assert_eq!(
            req.headers
                .get("x-amz-sso_bearer_token")
                .map(String::as_str),
            Some("sso-tok-refreshed")
        );
        MockResp::json(
            200,
            json!({
                "roleCredentials": {
                    "accessKeyId": "ASIAREFRESHED",
                    "secretAccessKey": "sec-refreshed",
                    "sessionToken": "sess-refreshed",
                    "expiration": (now_secs() + 3600) * 1000
                }
            }),
        )
    });

    let provider = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("legacy-sso")
        .with_config_path(&config_path)
        .with_sso_cache_dir(&cache_dir)
        .with_sso_oidc_base_url(&oidc_srv.base_url)
        .with_sso_portal_base_url(&portal_srv.base_url);

    let creds = provider.credentials(false).await.unwrap();
    assert_eq!(creds.access_key_id, "ASIAREFRESHED");

    let updated: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cache_file).unwrap()).unwrap();
    assert_eq!(updated["accessToken"], "sso-tok-refreshed");
    assert_eq!(updated["refreshToken"], "rt-rotated");
    assert!(parse_rfc3339_epoch_secs(updated["expiresAt"].as_str().unwrap()).unwrap() > now_secs());
}

#[tokio::test]
async fn aws_sso_expired_without_refresh_token_returns_clear_auth_expired() {
    let dir = TempDirGuard::new("sso_expired");
    let config_path = dir.path().join("config");
    let cache_dir = dir.path().join("sso_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    std::fs::write(
        &config_path,
        r#"
[profile expired-prof]
sso_start_url = https://exp.awsapps.com/start
sso_region = us-east-1
sso_account_id = 1234
sso_role_name = Dev
"#,
    )
    .unwrap();
    let key = aws_sso_cache_key(None, "https://exp.awsapps.com/start");
    std::fs::write(
        cache_dir.join(format!("{key}.json")),
        serde_json::to_vec(&json!({
            "startUrl": "https://exp.awsapps.com/start",
            "accessToken": "old",
            "expiresAt": "2020-01-01T00:00:00Z"
        }))
        .unwrap(),
    )
    .unwrap();

    let provider = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("expired-prof")
        .with_config_path(&config_path)
        .with_sso_cache_dir(&cache_dir);

    let err = provider.credentials(false).await.unwrap_err();
    match err {
        LlmError::AuthExpired { message, .. } => {
            assert!(message.contains("aws sso login"), "got: {message}");
        }
        other => panic!("expected AuthExpired, got {other:?}"),
    }
}

#[tokio::test]
async fn aws_sts_assume_role_chaining_web_identity_and_cycle_guard() {
    let dir = TempDirGuard::new("sts_chain");
    let creds_path = dir.path().join("credentials");
    let config_path = dir.path().join("config");
    let jwt_path = dir.path().join("web_identity_jwt");

    std::fs::write(
        &creds_path,
        "[base]\naws_access_key_id = AKIABASE\naws_secret_access_key = SECRETBASE\n",
    )
    .unwrap();
    std::fs::write(&jwt_path, "eyJhbGciOiJSUzI1NiJ9.payload.sig").unwrap();
    std::fs::write(
        &config_path,
        format!(
            r#"
[profile assumed]
source_profile = base
role_arn = arn:aws:iam::999999999999:role/BedrockCross
external_id = ext-77
region = us-east-1

[profile irsa]
role_arn = arn:aws:iam::888888888888:role/EksIrSa
web_identity_token_file = {}
role_session_name = pod-1

[profile cycle_a]
source_profile = cycle_b
role_arn = arn:aws:iam::1:role/A

[profile cycle_b]
source_profile = cycle_a
role_arn = arn:aws:iam::1:role/B
"#,
            jwt_path.display()
        ),
    )
    .unwrap();

    let exp_iso = format_rfc3339_utc(now_secs() + 3600);
    let sts_srv = MockHttpServer::start(move |req, _| {
        let body_str = String::from_utf8_lossy(&req.body);
        if body_str.contains("Action=AssumeRole&") {
            assert!(
                req.headers
                    .get("authorization")
                    .is_some_and(|a| a.starts_with("AWS4-HMAC-SHA256 Credential=AKIABASE/"))
            );
            assert!(body_str.contains("ExternalId=ext-77"));
            MockResp::text(
                200,
                "text/xml",
                format!(
                    "<AssumeRoleResponse><AssumeRoleResult><Credentials>\
                     <AccessKeyId>ASIAASSUMED</AccessKeyId>\
                     <SecretAccessKey>SECASSUMED</SecretAccessKey>\
                     <SessionToken>TOKASSUMED</SessionToken>\
                     <Expiration>{exp_iso}</Expiration>\
                     </Credentials></AssumeRoleResult></AssumeRoleResponse>"
                ),
            )
        } else {
            assert!(body_str.contains("Action=AssumeRoleWithWebIdentity"));
            assert!(body_str.contains("WebIdentityToken=eyJhbGciOiJSUzI1NiJ9.payload.sig"));
            MockResp::text(
                200,
                "text/xml",
                format!(
                    "<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials>\
                     <AccessKeyId>ASIAIRSA</AccessKeyId>\
                     <SecretAccessKey>SECIRSA</SecretAccessKey>\
                     <SessionToken>TOKIRSA</SessionToken>\
                     <Expiration>{exp_iso}</Expiration>\
                     </Credentials></AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>"
                ),
            )
        }
    });

    let assumed = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("assumed")
        .with_credentials_path(&creds_path)
        .with_config_path(&config_path)
        .with_sts_base_url(&sts_srv.base_url);
    let c1 = assumed.credentials(false).await.unwrap();
    assert_eq!(c1.access_key_id, "ASIAASSUMED");

    let irsa = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("irsa")
        .with_credentials_path(&creds_path)
        .with_config_path(&config_path)
        .with_sts_base_url(&sts_srv.base_url);
    let c2 = irsa.credentials(false).await.unwrap();
    assert_eq!(c2.access_key_id, "ASIAIRSA");

    let cycle = DefaultAwsCredentials::new()
        .with_env(false)
        .with_profile("cycle_a")
        .with_credentials_path(&creds_path)
        .with_config_path(&config_path);
    let err = cycle.credentials(false).await.unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }));
}

#[tokio::test]
async fn aws_container_creds_xml_and_credential_process_opt_in() {
    let (container_creds, exp) = parse_container_credentials_json(
        br#"{
            "AccessKeyId": "ASIACONTAINER",
            "SecretAccessKey": "SECCONTAINER",
            "Token": "TOKCONTAINER",
            "Expiration": "2026-12-05T12:00:00Z"
        }"#,
    )
    .unwrap();
    assert_eq!(container_creds.access_key_id, "ASIACONTAINER");
    assert!(exp.is_some());

    let (sts_creds, _) = parse_sts_credentials_xml(
        b"<Credentials><AccessKeyId>AK1</AccessKeyId><SecretAccessKey>SK1&amp;2</SecretAccessKey><SessionToken>ST1</SessionToken></Credentials>",
    )
    .unwrap();
    assert_eq!(sts_creds.secret_access_key.expose_secret(), "SK1&2");

    assert_eq!(
        parse_shell_words(r#"aws-vault exec "my profile" --prompt='no shell'"#).unwrap(),
        vec!["aws-vault", "exec", "my profile", "--prompt=no shell"]
    );
    // Same as Python's shlex.split: in double quotes only `"` and `\` are escaped.
    assert_eq!(
        parse_shell_words(r#"run "C:\tools\cred.exe" "say \"hi\" \\ \$HOME" a\ b"#).unwrap(),
        vec!["run", r"C:\tools\cred.exe", r#"say "hi" \ \$HOME"#, "a b"]
    );

    #[cfg(unix)]
    {
        let dir = TempDirGuard::new("cred_proc");
        let config_path = dir.path().join("config");
        std::fs::write(
            &config_path,
            r#"
[profile proc]
credential_process = printf '{"Version":1,"AccessKeyId":"AKIAPROC","SecretAccessKey":"SECPROC","SessionToken":"TOKPROC"}'
"#,
        )
        .unwrap();

        let disabled = DefaultAwsCredentials::new()
            .with_env(false)
            .with_profile("proc")
            .with_config_path(&config_path);
        assert!(matches!(
            disabled.credentials(false).await.unwrap_err(),
            LlmError::AuthExpired { .. }
        ));

        let enabled = disabled.with_credential_process(true);
        let c = enabled.credentials(false).await.unwrap();
        assert_eq!(c.access_key_id, "AKIAPROC");
        assert_eq!(c.session_token.unwrap().expose_secret(), "TOKPROC");
    }
}

struct RefreshTrackingSigner {
    policy: TrustedHostPolicy,
    refresh_flags: Arc<Mutex<Vec<bool>>>,
}

impl AuthSigner for RefreshTrackingSigner {
    fn host_policy(&self) -> &TrustedHostPolicy {
        &self.policy
    }

    fn sign_request<'a>(
        &'a self,
        req: &'a mut http::Request<Vec<u8>>,
        refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            self.refresh_flags.lock().unwrap().push(refresh);
            let tok = if refresh {
                "fresh-token"
            } else {
                "stale-token"
            };
            req.headers_mut().insert(
                "authorization",
                HeaderValue::from_str(&format!("Bearer {tok}")).unwrap(),
            );
            Ok(())
        })
    }
}

#[tokio::test]
async fn transport_retries_403_expired_token_and_classifies_aws_errors() {
    let srv = MockHttpServer::start(|req, attempt| {
        if attempt == 0 {
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer stale-token")
            );
            MockResp {
                status: 403,
                headers: vec![(
                    "x-amzn-errortype".into(),
                    "ExpiredTokenException:http://internal".into(),
                )],
                body: br#"{"message":"The security token included in the request is expired"}"#
                    .to_vec(),
            }
        } else {
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer fresh-token")
            );
            MockResp::json(200, json!({ "ok": true }))
        }
    });

    let flags = Arc::new(Mutex::new(Vec::new()));
    let signer = RefreshTrackingSigner {
        policy: TrustedHostPolicy::localhost_only(),
        refresh_flags: flags.clone(),
    };
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let ctx = CallContext::pinned("bedrock", "claude");
    let (status, _, bytes) = transport
        .send_json(
            &ctx,
            &signer,
            "bedrock",
            None,
            &format!("{}/test", srv.base_url),
            Method::POST,
            &[],
            Some(b"{}".to_vec()),
        )
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(&bytes[..], br#"{"ok":true}"#);
    assert_eq!(*flags.lock().unwrap(), vec![false, true]);

    let mut throttle_hdrs = HeaderMap::new();
    throttle_hdrs.insert(
        "x-amzn-errortype",
        HeaderValue::from_static("ThrottlingException"),
    );
    throttle_hdrs.insert("retry-after", HeaderValue::from_static("3"));
    assert!(matches!(
        classify_http_error(
            StatusCode::BAD_REQUEST,
            &throttle_hdrs,
            b"{}",
            "bedrock",
            None
        ),
        LlmError::RateLimited { .. }
    ));

    let mut quota_hdrs = HeaderMap::new();
    quota_hdrs.insert(
        "x-amzn-errortype",
        HeaderValue::from_static("ServiceQuotaExceededException"),
    );
    assert!(matches!(
        classify_http_error(StatusCode::BAD_REQUEST, &quota_hdrs, b"{}", "bedrock", None),
        LlmError::QuotaExceeded { .. }
    ));
}

#[tokio::test]
async fn bedrock_embeddings_token_count_rerank_media_s3_gcs_and_catalog() {
    let bedrock_srv = MockHttpServer::start(|req, _| {
        if req.target.ends_with("/invoke") && req.target.contains("titan-embed") {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(body["dimensions"], 256);
            assert_eq!(body["normalize"], true);
            MockResp::json(
                200,
                json!({
                    "embedding": vec![0.125; 256],
                    "inputTextTokenCount": 5
                }),
            )
        } else if req.target.ends_with("/invoke") && req.target.contains("cohere.embed") {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(body["input_type"], "search_query");
            assert_eq!(body["texts"].as_array().unwrap().len(), 2);
            MockResp::json(
                200,
                json!({
                    "embeddings": [[0.4, 0.5], [0.6, 0.7]],
                    "meta": { "billed_units": { "input_tokens": 9 } }
                }),
            )
        } else if req.target.ends_with("/count-tokens") {
            MockResp::json(200, json!({ "inputTokens": 42 }))
        } else if req.target == "/rerank" {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(
                body["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]
                    ["modelArn"],
                "arn:aws:bedrock:us-east-1::foundation-model/amazon.rerank-v1:0"
            );
            assert_eq!(
                body["rerankingConfiguration"]["bedrockRerankingConfiguration"]["numberOfResults"],
                1
            );
            MockResp::json(
                200,
                json!({
                    "results": [{ "index": 1, "relevanceScore": 0.95 }]
                }),
            )
        } else {
            MockResp::json(404, json!({ "message": "unexpected route" }))
        }
    });

    let signer = Arc::new(BearerAuthSigner::new(
        "bedrock-key",
        TrustedHostPolicy::localhost_only(),
    ));
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = BedrockConverseAdapter::new("bedrock", "us-east-1", transport.clone(), signer)
        .with_base_urls(&bedrock_srv.base_url, &bedrock_srv.base_url)
        .with_agent_runtime_base_url(&bedrock_srv.base_url);

    let ctx = CallContext::pinned("bedrock", "amazon.titan-embed-text-v2:0");
    let titan_emb = adapter
        .embed(
            &ctx,
            EmbeddingRequest::new("amazon.titan-embed-text-v2:0", vec!["hello".into()])
                .with_dimensions(256),
        )
        .await
        .unwrap();
    assert_eq!(titan_emb.embeddings, vec![vec![0.125; 256]]);
    assert_eq!(titan_emb.usage.input_tokens, 5);

    assert!(matches!(
        adapter
            .embed(
                &ctx,
                EmbeddingRequest::new("cohere.embed-english-v3", vec!["a".into()])
                    .with_dimensions(256)
            )
            .await,
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let cohere_emb = adapter
        .embed(
            &ctx,
            EmbeddingRequest::new("cohere.embed-english-v3", vec!["a".into(), "b".into()])
                .with_task(EmbeddingTask::RetrievalQuery),
        )
        .await
        .unwrap();
    assert_eq!(cohere_emb.embeddings.len(), 2);
    assert_eq!(cohere_emb.usage.input_tokens, 9);

    let tc = adapter
        .count_tokens(
            &ctx,
            TokenCountRequest::from_text("us.anthropic.claude-sonnet-4-6-v1:0", "count me"),
        )
        .await
        .unwrap();
    assert_eq!(tc.input_tokens, 42);

    let rr = adapter
        .rerank(&ctx, {
            let mut req = RerankRequest::new(
                "amazon.rerank-v1:0",
                "rust",
                vec!["doc0".into(), "doc1".into()],
            );
            req.top_n = Some(1);
            req
        })
        .await
        .unwrap();
    assert_eq!(rr.results.len(), 1);
    assert_eq!(rr.results[0].index, 1);

    // Video & s3Location media encoding + strict vs warn handling
    let media_req = ChatRequest::new(
        "us.amazon.nova-pro-v1:0",
        vec![Message::new(
            Role::User,
            vec![
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Video,
                    source: MediaSource::Url {
                        url: "s3://my-bucket/clip.mp4".into(),
                        mime_type: Some("video/mp4".into()),
                    },
                    detail: None,
                    cache_control: None,
                },
                ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Image,
                    source: MediaSource::Url {
                        url: "https://example.com/non-s3.png".into(),
                        mime_type: Some("image/png".into()),
                    },
                    detail: None,
                    cache_control: None,
                },
            ],
        )],
    );
    assert!(adapter.build_converse_body(&ctx, &media_req).is_err());
    let warn_ctx = ctx.clone().with_degradation(DegradationPolicy::WarnAndDrop);
    let (media_body, _, media_warnings) =
        adapter.build_converse_body(&warn_ctx, &media_req).unwrap();
    assert_eq!(
        media_body["messages"][0]["content"][0]["video"]["source"]["s3Location"]["uri"],
        "s3://my-bucket/clip.mp4"
    );
    assert_eq!(media_warnings.len(), 1);

    // S3BlobStager PUT + ListObjectsV2 + GET
    let stored_s3 = Arc::new(Mutex::new(Vec::<u8>::new()));
    let stored_s3_srv = stored_s3.clone();
    let s3_srv = MockHttpServer::start(move |req, _| {
        assert!(
            req.headers.get("authorization").is_some_and(
                |a| a.starts_with("AWS4-HMAC-SHA256") && a.contains("/s3/aws4_request")
            )
        );
        if req.method == "PUT" {
            *stored_s3_srv.lock().unwrap() = req.body.clone();
            MockResp::text(200, "text/plain", b"".to_vec())
        } else if req.target.contains("list-type=2") {
            MockResp::text(
                200,
                "application/xml",
                b"<ListBucketResult><Contents><Key>jobs/job1-out/res.jsonl.out</Key></Contents></ListBucketResult>".to_vec(),
            )
        } else {
            MockResp::text(
                200,
                "application/jsonl",
                stored_s3_srv.lock().unwrap().clone(),
            )
        }
    });

    let aws_creds = Arc::new(StaticAwsCredentials(AwsCredentials {
        access_key_id: "AKIAS3".into(),
        secret_access_key: SecretString::from("SECRETS3"),
        session_token: None,
    }));
    let s3_stager = S3BlobStager::new("my-bucket", "us-east-1", transport.clone(), aws_creds)
        .with_prefix("jobs")
        .with_endpoint_base_url(&s3_srv.base_url);
    let tmp = TempDirGuard::new("stagers");
    let in_file = tmp.path().join("in.jsonl");
    std::fs::write(&in_file, b"{\"recordId\":\"1\"}\n").unwrap();
    let staged_uri = s3_stager.stage_jsonl(&ctx, &in_file, "job1").await.unwrap();
    assert_eq!(staged_uri, "s3://my-bucket/jobs/job1.jsonl");
    let out_file = tmp.path().join("out.jsonl");
    s3_stager
        .download_jsonl(&ctx, "s3://my-bucket/jobs/job1-out/", &out_file)
        .await
        .unwrap();
    assert_eq!(std::fs::read(&out_file).unwrap(), b"{\"recordId\":\"1\"}\n");

    // GcsBlobStager PUT/POST + List + GET
    let stored_gcs = Arc::new(Mutex::new(Vec::<u8>::new()));
    let stored_gcs_srv = stored_gcs.clone();
    let gcs_srv = MockHttpServer::start(move |req, _| {
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer gcs-tok")
        );
        if req.method == "POST" {
            *stored_gcs_srv.lock().unwrap() = req.body.clone();
            MockResp::json(200, json!({ "name": "vertex/job1.jsonl" }))
        } else if req.target.contains("?prefix=") {
            MockResp::json(
                200,
                json!({ "items": [{ "name": "vertex/job1-out/predictions.jsonl" }] }),
            )
        } else {
            MockResp::text(
                200,
                "application/jsonl",
                stored_gcs_srv.lock().unwrap().clone(),
            )
        }
    });
    struct StaticGcsTok;
    impl TokenSource for StaticGcsTok {
        fn fetch_token<'a>(&'a self, _: bool) -> BoxFuture<'a, Result<SecretString, LlmError>> {
            Box::pin(async { Ok(SecretString::from("gcs-tok")) })
        }
    }
    let gcs_stager = GcsBlobStager::with_signer(
        "gcs-bucket",
        transport,
        Arc::new(crate::auth::DynamicTokenSigner::bearer(
            Arc::new(StaticGcsTok),
            TrustedHostPolicy::localhost_only(),
        )),
    )
    .with_prefix("vertex")
    .with_api_base_url(&gcs_srv.base_url);
    let gs_uri = gcs_stager
        .stage_jsonl(&ctx, &in_file, "job1")
        .await
        .unwrap();
    assert_eq!(gs_uri, "gs://gcs-bucket/vertex/job1.jsonl");
    let gcs_out = tmp.path().join("gcs_out.jsonl");
    gcs_stager
        .download_jsonl(&ctx, "gs://gcs-bucket/vertex/job1-out/", &gcs_out)
        .await
        .unwrap();
    assert_eq!(std::fs::read(&gcs_out).unwrap(), b"{\"recordId\":\"1\"}\n");

    // Built-in Bedrock catalog entries
    let cat = Catalog::builtin();
    assert!(cat.resolve("bedrock-sonnet").is_some_and(|e| e.zdr));
    assert!(cat.resolve("nova-pro").is_some_and(|e| e.zdr));
    assert!(cat.resolve("bedrock-embed").is_some());
    assert!(cat.resolve("bedrock-rerank").is_some());
}

struct AcmeMockAdapter {
    endpoint_id: String,
}

impl ChatModel for AcmeMockAdapter {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some(ModelCapabilities::default())
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            Ok({
                let mut resp = ChatResponse::new(
                    Message::assistant(format!("acme:{}", req.model)),
                    FinishReason::Stop,
                );
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "acme_v1".into();
                    meta.resolved_model = req.model;
                    meta
                };
                resp
            })
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async {
            Err(LlmError::unsupported(
                "streaming",
                self.endpoint_id.clone(),
                "",
            ))
        })
    }
}

struct AcmePlugin;

impl ProviderPlugin for AcmePlugin {
    fn name(&self) -> &str {
        "acme_v1"
    }

    fn register(&self, id: String, _transport: &HttpTransport) -> Result<EndpointEntry, LlmError> {
        let adapter = Arc::new(AcmeMockAdapter {
            endpoint_id: id.clone(),
        });
        Ok(EndpointEntry::custom(id, self.name())
            .with_chat(adapter)
            .with_zdr(true))
    }
}

#[tokio::test]
async fn big4_parity_openai_responses_embeddings_vertex_global_and_custom_plugin() {
    let oai_srv = MockHttpServer::start(|req, _| {
        if req.target == "/responses" {
            MockResp::json(
                200,
                json!({
                    "id": "resp_1",
                    "model": "gpt-5.4-mini",
                    "status": "completed",
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": "hello responses" }]
                    }],
                    "usage": { "input_tokens": 3, "output_tokens": 2 }
                }),
            )
        } else if req.target == "/embeddings" {
            MockResp::json(
                200,
                json!({
                    "data": [{ "embedding": [0.9, 0.1], "index": 0 }],
                    "usage": { "prompt_tokens": 4, "total_tokens": 4 }
                }),
            )
        } else {
            MockResp::json(404, json!({ "error": "not found" }))
        }
    });

    let client = Client::builder()
        .with_provider("openai", Provider::OPENAI.at(&oai_srv.base_url), "sk-test")
        .unwrap()
        .with_plugin("acme", &AcmePlugin)
        .unwrap()
        .build();

    let oai_ctx = CallContext::pinned("openai", "gpt-5.4-mini");
    let chat_resp = client
        .chat(
            &oai_ctx,
            ChatRequest::new("gpt-5.4-mini", vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    assert_eq!(chat_resp.text(), "hello responses");

    let emb_resp = client
        .embed(
            &CallContext::pinned("openai", "text-embedding-3-large"),
            EmbeddingRequest::new("text-embedding-3-large", vec!["hello".into()]),
        )
        .await
        .unwrap();
    assert_eq!(emb_resp.embeddings, vec![vec![0.9, 0.1]]);

    // Custom ProviderPlugin
    let acme_resp = client
        .chat(
            &CallContext::pinned("acme", "acme-70b"),
            ChatRequest::new("acme-70b", vec![Message::user("ping")]),
        )
        .await
        .unwrap();
    assert_eq!(acme_resp.text(), "acme:acme-70b");
    assert_eq!(client.endpoints()["acme"].protocol, WireProtocol::Custom);
    assert_eq!(
        client.endpoints()["acme"].custom_protocol.as_deref(),
        Some("acme_v1")
    );

    // Vertex global endpoint resolves to https://aiplatform.googleapis.com (no `global-` prefix)
    let vertex_srv =
        MockHttpServer::start(|req, _| {
            assert!(req.target.contains(
                "/locations/global/publishers/google/models/gemini-2.5-flash:countTokens"
            ));
            MockResp::json(200, json!({ "totalTokens": 7 }))
        });
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let v_global = VertexAdapter::new(
        "vertex",
        "my-proj",
        "global",
        transport,
        // Only a dummy host is trusted, so the request is refused before any network I/O and the
        // error names the URL the adapter built.
        Arc::new(NoAuthSigner::with_policy(TrustedHostPolicy::https_hosts([
            "example.invalid",
        ]))),
    );
    let err = v_global
        .count_tokens(
            &CallContext::pinned("vertex", "gemini-2.5-flash"),
            TokenCountRequest::from_text("gemini-2.5-flash", "hello"),
        )
        .await
        .expect_err("host policy must refuse the default Vertex host");
    let msg = err.to_string();
    assert!(
        msg.contains("aiplatform.googleapis.com") && !msg.contains("global-aiplatform"),
        "global location must resolve to https://aiplatform.googleapis.com: {msg}"
    );

    let v_mock = VertexAdapter::new(
        "vertex",
        "my-proj",
        "global",
        HttpTransport::new(TransportConfig::default()).unwrap(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_url(&vertex_srv.base_url);
    let v_tc = v_mock
        .count_tokens(
            &CallContext::pinned("vertex", "gemini-2.5-flash"),
            TokenCountRequest::from_text("gemini-2.5-flash", "hello"),
        )
        .await
        .unwrap();
    assert_eq!(v_tc.input_tokens, 7);
    let _ = Bytes::new();
}

#[tokio::test]
async fn transport_sends_the_context_traceparent_and_request_id() {
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let srv = MockHttpServer::start(move |req, _| {
        assert_eq!(
            req.headers.get("traceparent").map(String::as_str),
            Some(traceparent)
        );
        assert_eq!(
            req.headers.get("x-client-request-id").map(String::as_str),
            Some("req-1")
        );
        MockResp::json(200, json!({ "ok": true }))
    });
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let ctx = CallContext::pinned("ep", "m")
        .with_request_id("req-1")
        .with_traceparent(traceparent);
    let (status, _, _) = transport
        .send_json(
            &ctx,
            &NoAuthSigner::with_policy(TrustedHostPolicy::localhost_only()),
            "ep",
            None,
            &format!("{}/test", srv.base_url),
            Method::POST,
            &[],
            Some(b"{}".to_vec()),
        )
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK);
}

#[test]
fn rfc4231_hmac_and_aws_sigv4_signing_and_sts_headers() {
    // RFC 4231 Test Case 2 (Key = "Jefe", Data = "what do ya want for nothing?")
    let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        hex_encode(&mac),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );

    // Official AWS SigV4 key derivation chain check (20150830 / us-east-1 / iam)
    let k_date = hmac_sha256(b"AWS4wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", b"20150830");
    let k_region = hmac_sha256(&k_date, b"us-east-1");
    let k_service = hmac_sha256(&k_region, b"iam");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    assert_eq!(
        hex_encode(&k_signing),
        "c4afb1cc5771d871763a393e44b703571b55cc28424d1a5e86da6ed3c154a4b9"
    );

    // Full Bedrock SigV4 signing with STS session token & TrustedHostPolicy enforcement
    let creds = AwsCredentials {
        access_key_id: "AKIDEXAMPLE".into(),
        secret_access_key: SecretString::from("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"),
        session_token: Some(SecretString::from("sts-session-token-xyz")),
    };
    let signer =
        AwsSigV4Signer::bedrock("us-east-1", Arc::new(StaticAwsCredentials(creds.clone())));
    assert!(
        signer
            .host_policy()
            .validate_url(
                "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude/converse"
            )
            .is_ok()
    );
    assert!(
        signer
            .host_policy()
            .validate_url("https://evil.example.com/converse")
            .is_err()
    );

    let body = br#"{"messages":[]}"#.to_vec();
    let mut req = http::Request::builder()
        .method("POST")
        .uri("https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse")
        .body(body.clone())
        .unwrap();

    signer
        .sign_request_at(&mut req, &creds, "20150830T123600Z")
        .unwrap();
    assert_eq!(req.headers()["x-amz-date"], "20150830T123600Z");
    assert_eq!(req.headers()["x-amz-content-sha256"], sha256_hex(&body));
    assert_eq!(
        req.headers()["x-amz-security-token"],
        "sts-session-token-xyz"
    );
    let auth = req.headers()["authorization"].to_str().unwrap();
    assert!(auth.starts_with(
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/bedrock/aws4_request, SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-security-token, Signature="
    ));
}

#[test]
fn gcp_adc_and_azure_entra_oauth_parsers() {
    let adc_json = br#"{
        "client_id": "123.apps.googleusercontent.com",
        "client_secret": "sec-abc",
        "refresh_token": "1//refresh",
        "type": "authorized_user"
    }"#;
    let adc = parse_authorized_user_adc(adc_json).unwrap();
    assert_eq!(adc.client_id, "123.apps.googleusercontent.com");
    assert_eq!(adc.refresh_token, "1//refresh");

    let tok_resp =
        br#"{"access_token":"ya29.test-gcp-token","expires_in":3599,"token_type":"Bearer"}"#;
    let sec = parse_oauth_token_response(tok_resp).unwrap();
    assert_eq!(sec.expose_secret(), "ya29.test-gcp-token");

    let entra = AzureEntraTokenSource::new(dummy_transport(), "tenant-1", "client-1", "secret-1");
    let form = entra.build_token_form_body();
    assert!(form.contains("client_id=client-1"));
    assert!(form.contains("grant_type=client_credentials"));
    assert!(form.contains("cognitiveservices.azure.com"));

    let entra_tok = AzureEntraTokenSource::parse_entra_token_response(
        br#"{"access_token":"eyJ.entra.jwt","expires_in":3600}"#,
    )
    .unwrap();
    assert_eq!(entra_tok.expose_secret(), "eyJ.entra.jwt");
}

#[test]
fn aws_ini_and_imds_json_parsers_work() {
    use crate::cloud_auth::aws::config::parse_aws_credentials_ini;
    use crate::cloud_auth::aws::imds::parse_imds_credentials_with_expiry;

    let ini = r#"
# comment
[default]
aws_access_key_id = AKIA_DEFAULT
aws_secret_access_key = sec_default

[profile prod]
aws_access_key_id = ASIA_PROD ; inline comment
aws_secret_access_key = sec_prod
aws_session_token = tok_prod
"#;
    let c1 = parse_aws_credentials_ini(ini, "default").unwrap();
    assert_eq!(c1.access_key_id, "AKIA_DEFAULT");
    assert!(c1.session_token.is_none());

    let c2 = parse_aws_credentials_ini(ini, "prod").unwrap();
    assert_eq!(c2.access_key_id, "ASIA_PROD");
    assert_eq!(
        c2.session_token.as_ref().map(|s| s.expose_secret()),
        Some("tok_prod")
    );
    assert!(parse_aws_credentials_ini(ini, "missing").is_none());

    let imds_bytes =
        br#"{"AccessKeyId":"ASIAIMDS","SecretAccessKey":"sec_imds","Token":"tok_imds"}"#;
    let c3 = parse_imds_credentials_with_expiry(imds_bytes).unwrap().0;
    assert_eq!(c3.access_key_id, "ASIAIMDS");
    assert_eq!(c3.secret_access_key.expose_secret(), "sec_imds");
    assert_eq!(
        c3.session_token.as_ref().map(|s| s.expose_secret()),
        Some("tok_imds")
    );
}
