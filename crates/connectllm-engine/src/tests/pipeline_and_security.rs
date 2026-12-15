use crate::auth::TokenSource;
use crate::transport::validate_relative_path;
use crate::transport::{HttpTransport, RawHttpEndpoint, TransportConfig};
use connectllm_core::{CallContext, LlmError, RawHttpRequest, RawTransport, TrustedHostPolicy};
use http::Method;
use std::sync::Arc;

#[tokio::test]
async fn raw_transport_rejects_ssrf_relative_paths() {
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let signer = Arc::new(crate::auth::NoAuthSigner::localhost());
    let raw = RawHttpEndpoint {
        endpoint_id: "local".into(),
        base_url: "http://127.0.0.1:11434".into(),
        transport,
        signer,
    };
    let ctx = CallContext::pinned("local", "m");

    for bad_path in [
        "https://evil.com/steal",
        "//evil.com/steal",
        "/api/../admin",
        "/api/%2e%2e/admin",
        "/api/%2E%2E/admin",
        "/api/.%2e/admin",
        "/api/..%2Fadmin",
        "/api@evil.com",
        "relative-no-slash",
    ] {
        assert!(validate_relative_path(bad_path).is_err());
        let err = raw
            .send_raw(
                &ctx,
                RawHttpRequest {
                    method: Method::GET,
                    relative_path: bad_path.into(),
                    headers: Vec::new(),
                    body: None,
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, LlmError::InvalidRequest { .. }));
    }
}

#[tokio::test]
async fn transport_enforces_max_response_bytes() {
    use crate::transport::{collect_bounded_chunks, redact_secrets};
    use bytes::Bytes;
    use http::StatusCode;

    let ctx = CallContext::pinned("local", "m");
    let ok_stream = futures_util::stream::iter(vec![
        Ok::<Bytes, std::io::Error>(Bytes::from_static(b"hello ")),
        Ok(Bytes::from_static(b"world")),
    ]);
    let collected =
        collect_bounded_chunks(&ctx, ok_stream, 128, "local", Some("m"), StatusCode::OK)
            .await
            .unwrap();
    assert_eq!(collected, Bytes::from_static(b"hello world"));

    let big_stream = futures_util::stream::iter(vec![
        Ok::<Bytes, std::io::Error>(Bytes::from(vec![b'x'; 80])),
        Ok(Bytes::from(vec![b'y'; 80])),
    ]);
    let err = collect_bounded_chunks(&ctx, big_stream, 128, "local", Some("m"), StatusCode::OK)
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::Transient { .. }), "got {err:?}");

    // Also verify redact_secrets handles AKIA, x-goog-api-key:, and repeated sk- tokens without looping
    let scrubbed =
        redact_secrets("sk-abc123 sk-def456 AKIAIOSFODNN7EXAMPLE x-goog-api-key:secret_gem");
    assert!(!scrubbed.contains("abc123"));
    assert!(!scrubbed.contains("def456"));
    assert!(!scrubbed.contains("IOSFODNN7EXAMPLE"));
    assert!(!scrubbed.contains("secret_gem"));
}

#[tokio::test]
async fn gcp_adc_metadata_policy_and_token_parsing() {
    let gce_policy = TrustedHostPolicy::gce_metadata_only();
    assert!(gce_policy
        .validate_url(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
        )
        .is_ok());
    assert!(gce_policy.validate_url("http://evil.com/token").is_err());

    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let src = crate::cloud_auth::GcpAdcTokenSource::new(transport)
        .with_adc_path("/nonexistent/adc.json")
        .with_metadata_url("http://evil.com/steal");
    let err = src.fetch_token(true).await.unwrap_err();
    assert!(
        matches!(err, LlmError::InvalidRequest { .. }),
        "expected TrustedHostPolicy rejection before network I/O, got {err:?}"
    );

    let tok = crate::cloud_auth::parse_oauth_token_response(
        br#"{"access_token":"ya29.mock_metadata_token","expires_in":3600}"#,
    )
    .unwrap();
    assert_eq!(tok.expose_secret(), "ya29.mock_metadata_token");
}

#[test]
fn redact_secrets_unicode_truncation_header_whitespace_and_expanded_prefixes() {
    use crate::transport::redact_secrets;

    // 1. Multi-byte UTF-8 boundary past 512 bytes must not panic
    let emoji_prefix = "🚀".repeat(130); // 520 bytes!
    let long = format!("{emoji_prefix} sk-supersecretkey123456");
    let truncated = redact_secrets(&long);
    assert!(truncated.ends_with("...[truncated]"));

    // 2. Space after header colon and new secret prefixes (ASIA, ya29., eyJ, github_pat_)
    let mixed = concat!(
        "x-api-key: secret_ant_123 ",
        "Authorization: Bearer tok_bearer_99 ",
        "ASIAIOSFODNN7EXAMPLE ",
        "ya29.a0AfH6SMC_token ",
        "eyJhbGciOiJIUzI1NiJ9.payload.sig ",
        "github_pat_11ABCDEF"
    );
    let out = redact_secrets(mixed);
    assert!(!out.contains("secret_ant_123"), "out={out}");
    assert!(!out.contains("tok_bearer_99"), "out={out}");
    assert!(!out.contains("IOSFODNN7EXAMPLE"), "out={out}");
    assert!(!out.contains("a0AfH6SMC_token"), "out={out}");
    assert!(!out.contains("HbGciOi"), "out={out}");
    assert!(!out.contains("11ABCDEF"), "out={out}");
}

#[test]
fn classify_http_error_distinguishes_401_403_413_and_json_request_id() {
    use crate::transport::classify_http_error;
    use http::{HeaderMap, StatusCode};

    let empty_headers = HeaderMap::new();

    // 401 -> AuthExpired
    let err_401 = classify_http_error(
        StatusCode::UNAUTHORIZED,
        &empty_headers,
        br#"{"error":{"type":"authentication_error","message":"invalid api key"}}"#,
        "anthropic",
        Some("claude-sonnet-4-6"),
    );
    assert!(matches!(err_401, LlmError::AuthExpired { .. }));

    // 403 permission_error -> InvalidRequest + JSON body request_id fallback
    let err_403_perm = classify_http_error(
        StatusCode::FORBIDDEN,
        &empty_headers,
        br#"{"type":"error","request_id":"req_body_1","error":{"type":"permission_error","message":"not allowed"}}"#,
        "anthropic",
        None,
    );
    match err_403_perm {
        LlmError::InvalidRequest { provenance, .. } => {
            assert_eq!(
                provenance.provider_request_id.as_deref(),
                Some("req_body_1")
            );
        }
        other => panic!("expected InvalidRequest for 403 permission_error, got {other:?}"),
    }

    // 403 with "expired" -> AuthExpired
    let err_403_exp = classify_http_error(
        StatusCode::FORBIDDEN,
        &empty_headers,
        br#"{"error":{"message":"session token expired"}}"#,
        "bedrock",
        None,
    );
    assert!(matches!(err_403_exp, LlmError::AuthExpired { .. }));

    // 413 PAYLOAD_TOO_LARGE / request_too_large -> ContextOverflow
    let err_413 = classify_http_error(
        StatusCode::PAYLOAD_TOO_LARGE,
        &empty_headers,
        br#"{"error":{"type":"request_too_large","message":"request exceeds max bytes"}}"#,
        "anthropic",
        None,
    );
    assert!(matches!(err_413, LlmError::ContextOverflow { .. }));

    // 529 overloaded -> Transient
    let err_529 = classify_http_error(
        StatusCode::from_u16(529).unwrap(),
        &empty_headers,
        br#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        "anthropic",
        None,
    );
    assert!(matches!(err_529, LlmError::Transient { .. }));
}

#[test]
fn audit_redaction_handles_unicode() {
    let _ = crate::transport::redact_secrets("Authorization: résumé");
}
