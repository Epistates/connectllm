//! The Vertex factory reads its token through GCP Application Default Credentials, which
//! starts with the `GOOGLE_OAUTH_ACCESS_TOKEN` environment variable. Setting a variable is only
//! sound while no other thread reads the environment, so this test has its own binary.

mod common;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use common::{mem_ledger, read_body_json, spawn_upstream};
use connectllm_core::CallContext;
use connectllm_engine::Client;
use connectllm_engine::Provider;
use connectllm_gateway::{GatewayState, VirtualKeyStore, build_router};
use std::sync::Arc;
use tower::ServiceExt;

#[tokio::test]
async fn gateway_token_count_and_gemini_embed_routes_and_vertex_custom_discovery() {
    let addr = spawn_upstream(
        axum::Router::new()
            .route(
                "/v1/messages/count_tokens",
                axum::routing::post(|| async {
                    axum::Json(serde_json::json!({ "input_tokens": 17 }))
                }),
            )
            .route(
                "/v1/responses/input_tokens",
                axum::routing::post(|| async {
                    axum::Json(serde_json::json!({
                        "object": "response.input_tokens",
                        "input_tokens": 23
                    }))
                }),
            )
            .route(
                "/v1beta/models/{action}",
                axum::routing::post(
                    |axum::extract::Path(action): axum::extract::Path<String>| async move {
                        if action.ends_with(":countTokens") {
                            axum::Json(serde_json::json!({ "totalTokens": 31 }))
                        } else {
                            axum::Json(serde_json::json!({
                                "embedding": { "values": [0.1, 0.2, 0.3] }
                            }))
                        }
                    },
                ),
            )
            .route(
                "/v1beta1/publishers/{publisher}/models",
                axum::routing::get(
                    |axum::extract::Path(publisher): axum::extract::Path<String>| async move {
                        axum::Json(serde_json::json!({
                            "publisherModels": [{
                                "name": format!("publishers/{publisher}/models/vertex-custom-1"),
                                "versionId": "001"
                            }]
                        }))
                    },
                ),
            ),
    )
    .await;

    let base = format!("http://{addr}");
    // Verify VertexFactory with custom base_url + vertex_publishers wires discovery
    use connectllm_gateway::{EndpointConfig, ProviderRegistry};
    let mut cfg_ep = EndpointConfig::default();
    cfg_ep.id = "vertex-custom".into();
    cfg_ep.protocol = "vertex_generate".into();
    cfg_ep.base_url = base.clone();
    cfg_ep.project = Some("proj-1".into());
    cfg_ep.location = Some("us-central1".into());
    cfg_ep.allowed_hosts = vec![format!("127.0.0.1:{}", addr.port())];
    cfg_ep.vertex_publishers = vec!["google".into(), "anthropic".into()];
    cfg_ep.zdr = Some(true);
    // SAFETY: this test binary holds only this one test, and the variable is set before the
    // registry builds any client, so no other thread reads the environment concurrently.
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("GOOGLE_OAUTH_ACCESS_TOKEN", "test-vertex-token");
    }
    let reg = ProviderRegistry::with_builtins();
    let builder = reg
        .apply_endpoints(&[cfg_ep], Client::builder())
        .unwrap()
        .with_provider("ant", Provider::ANTHROPIC.at(&base), "ant-key")
        .unwrap()
        .with_provider("oai", Provider::OPENAI.at(format!("{base}/v1")), "oai-key")
        .unwrap()
        .with_provider(
            "gem",
            Provider::GEMINI.at(format!("{base}/v1beta")),
            "gem-key",
        )
        .unwrap();
    let client = builder.build();

    assert!(client.endpoints()["vertex-custom"].discovery.is_some());
    let ctx = CallContext::pinned("vertex-custom", "");
    let vertex_models = client.list_models(&ctx, "vertex-custom").await.unwrap();
    assert!(vertex_models.iter().any(|m| m.id == "vertex-custom-1"));
    assert!(
        vertex_models
            .iter()
            .any(|m| m.id == "publishers/anthropic/models/vertex-custom-1")
    );

    let ledger = mem_ledger();
    let state = Arc::new(GatewayState::new(
        client,
        VirtualKeyStore::new(Vec::new()),
        ledger,
    ));
    let app = build_router(state);

    let r_ant = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/messages/count_tokens")
                .header("x-connectllm-endpoint", "ant")
                .body(Body::from(
                    r#"{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ant.status(), StatusCode::OK);
    assert_eq!(read_body_json(r_ant).await["input_tokens"], 17);

    let r_oai = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1/responses/input_tokens")
                .header("x-connectllm-endpoint", "oai")
                .body(Body::from(r#"{"model":"gpt-5.4-mini","input":"hi"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_oai.status(), StatusCode::OK);
    let oai_json = read_body_json(r_oai).await;
    assert_eq!(oai_json["object"], "response.input_tokens");
    assert_eq!(oai_json["input_tokens"], 23);

    let r_gem_tc = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1beta/models/gemini-2.5-pro:countTokens")
                .header("x-connectllm-endpoint", "gem")
                .body(Body::from(
                    r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_gem_tc.status(), StatusCode::OK);
    assert_eq!(read_body_json(r_gem_tc).await["totalTokens"], 31);

    let r_gem_emb = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .header("content-type", "application/json")
                .uri("/v1beta/models/text-embedding-004:embedContent")
                .header("x-connectllm-endpoint", "gem")
                .body(Body::from(r#"{"content":{"parts":[{"text":"embed me"}]}}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_gem_emb.status(), StatusCode::OK);
    let emb_body = read_body_json(r_gem_emb).await;
    let first_val = emb_body["embedding"]["values"][0].as_f64().unwrap();
    assert!((first_val - 0.1).abs() < 1e-6);
}
