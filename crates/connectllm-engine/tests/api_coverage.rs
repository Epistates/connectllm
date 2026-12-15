mod common;

use common::{MockResp, spawn_mock_server};
use connectllm_core::{
    BatchInput, BatchItem, BatchState, BatchSubmitRequest, CallContext, ChatRequest, Message,
    ModelDiscovery, RawHttpRequest, RerankRequest, TrustedHostPolicy,
};
use connectllm_engine::Client;
use connectllm_engine::Provider;
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::protocols::BedrockConverseAdapter;
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Value, json};
use std::sync::Arc;

#[tokio::test]
async fn gemini_batch_submit_status_cancel_and_stream_inlined_responses() {
    let (url, captured) = spawn_mock_server(|req| {
        if req.method == "POST"
            && req.target == "/v1beta/models/gemini-2.5-pro:batchGenerateContent"
        {
            return MockResp::json(
                200,
                json!({
                    "name": "batches/job_123",
                    "state": "BATCH_STATE_PENDING",
                    "metadata": {
                        "batchStats": {
                            "requestCount": "2",
                            "successfulRequestCount": "0",
                            "failedRequestCount": "0"
                        }
                    }
                }),
            );
        }
        if req.method == "GET" && req.target == "/v1beta/batches/job_123" {
            return MockResp::json(
                200,
                json!({
                    "name": "batches/job_123",
                    "model": "models/gemini-2.5-pro",
                    "state": "BATCH_STATE_SUCCEEDED",
                    "metadata": {
                        "batchStats": {
                            "requestCount": "2",
                            "successfulRequestCount": "1",
                            "failedRequestCount": "1"
                        }
                    },
                    "dest": {
                        "inlinedResponses": {
                            "inlinedResponses": [
                                {
                                    "metadata": { "key": "row-1" },
                                    "response": {
                                        "candidates": [{
                                            "content": {
                                                "role": "model",
                                                "parts": [{ "text": "hello from batch" }]
                                            },
                                            "finishReason": "STOP"
                                        }],
                                        "usageMetadata": {
                                            "promptTokenCount": 5,
                                            "candidatesTokenCount": 3
                                        }
                                    }
                                },
                                {
                                    "metadata": { "key": "row-2" },
                                    "error": { "code": 400, "message": "row failed" }
                                }
                            ]
                        }
                    }
                }),
            );
        }
        if req.method == "POST" && req.target == "/v1beta/batches/job_123:cancel" {
            return MockResp::text(200, "application/json", "{}");
        }
        MockResp::text(404, "application/json", "{}")
    });

    let client = Client::builder()
        .with_provider(
            "gemini",
            Provider::GEMINI.at(format!("{url}/v1beta")),
            "gem-key",
        )
        .unwrap()
        .build();
    let ctx = CallContext::pinned("gemini", "gemini-2.5-pro");

    let submit_req = BatchSubmitRequest::new(
        "gemini-2.5-pro",
        BatchInput::Inline {
            items: vec![
                BatchItem {
                    custom_id: "row-1".into(),
                    request: ChatRequest::new("gemini-2.5-pro", vec![Message::user("hi 1")]),
                },
                BatchItem {
                    custom_id: "row-2".into(),
                    request: ChatRequest::new("gemini-2.5-pro", vec![Message::user("hi 2")]),
                },
            ],
        },
        "idem-gem-1",
    );

    let submitted = client.submit_batch(&ctx, submit_req).await.unwrap();
    assert_eq!(submitted.id, "batches/job_123");
    assert_eq!(submitted.state, BatchState::Validating);
    assert_eq!(submitted.total, 2);

    let status = client
        .batch_status(&ctx, "gemini", "batches/job_123")
        .await
        .unwrap();
    assert_eq!(status.state, BatchState::Completed);
    assert_eq!(status.completed, 1);
    assert_eq!(status.failed, 1);

    let mut stream = client
        .stream_batch_results(&ctx, "gemini", "batches/job_123")
        .await
        .unwrap();
    let mut rows = Vec::new();
    while let Some(item) = stream.next().await {
        rows.push(item.unwrap());
    }
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].custom_id, "row-1");
    assert_eq!(rows[0].result.as_ref().unwrap().text(), "hello from batch");
    assert_eq!(rows[1].custom_id, "row-2");
    assert!(rows[1].result.is_err());

    let cancelled = client
        .cancel_batch(&ctx, "gemini", "batches/job_123")
        .await
        .unwrap();
    assert_eq!(cancelled.state, BatchState::Cancelling);

    let reqs = captured.lock().unwrap();
    let submit_body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(
        submit_body["batch"]["input_config"]["requests"]["requests"][0]["metadata"]["key"],
        "row-1"
    );
}

#[tokio::test]
async fn azure_openai_batch_and_raw_transport_append_api_version_and_resource_paths() {
    let (url, captured) = spawn_mock_server(|req| {
        if req.method == "POST" && req.target == "/openai/files?api-version=2024-10-21" {
            return MockResp::json(200, json!({ "id": "file-az-1" }));
        }
        if req.method == "POST" && req.target == "/openai/batches?api-version=2024-10-21" {
            return MockResp::json(
                200,
                json!({
                    "id": "batch_az_1",
                    "status": "validating",
                    "request_counts": { "total": 1, "completed": 0, "failed": 0 }
                }),
            );
        }
        if req.method == "GET" && req.target == "/openai/batches/batch_az_1?api-version=2024-10-21"
        {
            return MockResp::json(
                200,
                json!({
                    "id": "batch_az_1",
                    "status": "completed",
                    "output_file_id": "file-az-out-1",
                    "request_counts": { "total": 1, "completed": 1, "failed": 0 }
                }),
            );
        }
        if req.method == "GET"
            && req.target == "/openai/files/file-az-out-1/content?api-version=2024-10-21"
        {
            return MockResp::json(
                200,
                json!({
                    "custom_id": "az-1",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "id": "chatcmpl-az",
                            "model": "gpt-4o",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": "azure batch ok" },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 4, "completion_tokens": 3 }
                        }
                    }
                }),
            );
        }
        if req.method == "GET" && req.target == "/openai/models?api-version=2024-10-21" {
            return MockResp::json(200, json!({ "data": [{ "id": "gpt-4o" }] }));
        }
        if req.method == "POST"
            && req.target == "/openai/deployments/dep1/chat/completions?api-version=2024-10-21"
        {
            return MockResp::json(200, json!({ "ok": true }));
        }
        MockResp::text(404, "application/json", "{}")
    });

    let client = Client::builder()
        .with_azure_openai_api_key("azure", &url, "dep1", "2024-10-21", "az-key")
        .unwrap()
        .build();
    let ctx = CallContext::pinned("azure", "dep1");

    let job = client
        .submit_batch(&ctx, {
            let mut req = BatchSubmitRequest::new(
                "dep1",
                BatchInput::Inline {
                    items: vec![BatchItem {
                        custom_id: "az-1".into(),
                        request: ChatRequest::new("dep1", vec![Message::user("hi")]),
                    }],
                },
                "az-idem",
            );
            req.completion_window_hours = Some(24);
            req
        })
        .await
        .unwrap();
    assert_eq!(job.id, "batch_az_1");
    assert_eq!(job.state, BatchState::Validating);

    let mut rows = client
        .stream_batch_results(&ctx, "azure", "batch_az_1")
        .await
        .unwrap();
    let first = rows.next().await.unwrap().unwrap();
    assert_eq!(first.result.unwrap().text(), "azure batch ok");

    // Raw transport targeting both resource-level /openai/models and deployment-level /chat/completions
    let raw_models = client
        .send_raw(
            &ctx,
            "azure",
            RawHttpRequest {
                method: Method::GET,
                relative_path: "/openai/models".into(),
                headers: vec![],
                body: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(raw_models.status, 200);

    let raw_chat = client
        .send_raw(
            &ctx,
            "azure",
            RawHttpRequest {
                method: Method::POST,
                relative_path: "/chat/completions".into(),
                headers: vec![],
                body: Some(b"{}".to_vec().into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(raw_chat.status, 200);

    let reqs = captured.lock().unwrap();
    let batch_create = reqs
        .iter()
        .find(|r| r.target == "/openai/batches?api-version=2024-10-21")
        .unwrap();
    let batch_body: Value = serde_json::from_slice(&batch_create.body).unwrap();
    assert_eq!(batch_body["endpoint"], "/chat/completions");
}

#[tokio::test]
async fn bedrock_discovery_includes_embeddings_and_raw_transport_routes_three_planes() {
    let (runtime_url, runtime_captured) =
        spawn_mock_server(|_req| MockResp::json(200, json!({ "plane": "runtime" })));
    let (control_url, control_captured) = spawn_mock_server(|req| {
        if req.target.starts_with("/foundation-models") {
            return MockResp::json(
                200,
                json!({
                    "modelSummaries": [
                        {
                            "modelId": "anthropic.claude-sonnet-4-20250514-v1:0",
                            "modelName": "Claude Sonnet 4",
                            "providerName": "Anthropic",
                            "outputModalities": ["TEXT"]
                        },
                        {
                            "modelId": "amazon.titan-embed-text-v2:0",
                            "modelName": "Titan Text Embeddings V2",
                            "providerName": "Amazon",
                            "outputModalities": ["EMBEDDING"]
                        }
                    ]
                }),
            );
        }
        if req.target.starts_with("/inference-profiles") {
            return MockResp::json(200, json!({ "inferenceProfileSummaries": [] }));
        }
        MockResp::json(200, json!({ "plane": "control" }))
    });
    let (agent_url, agent_captured) =
        spawn_mock_server(|_req| MockResp::json(200, json!({ "plane": "agent_runtime" })));

    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        transport,
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_urls(&runtime_url, &control_url)
    .with_agent_runtime_base_url(&agent_url);

    let ctx = CallContext::pinned("bedrock", "");
    let models = adapter.list_models(&ctx).await.unwrap();
    let titan = models
        .iter()
        .find(|m| m.id == "amazon.titan-embed-text-v2:0")
        .unwrap();
    assert!(titan.supports_embeddings);
    assert!(!titan.supports_chat);

    let client = Client::builder()
        .with_bedrock_custom(
            "bedrock",
            "us-east-1",
            &runtime_url,
            &control_url,
            &agent_url,
            Arc::new(NoAuthSigner::localhost()),
            None,
            None,
        )
        .unwrap()
        .build();

    let r_rt = client
        .send_raw(
            &ctx,
            "bedrock",
            RawHttpRequest {
                method: Method::POST,
                relative_path: "/model/test/converse".into(),
                headers: vec![],
                body: Some(b"{}".to_vec().into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&r_rt.body).unwrap()["plane"],
        "runtime"
    );

    let r_ctrl = client
        .send_raw(
            &ctx,
            "bedrock",
            RawHttpRequest {
                method: Method::GET,
                relative_path: "/guardrails".into(),
                headers: vec![],
                body: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&r_ctrl.body).unwrap()["plane"],
        "control"
    );

    let r_agent = client
        .send_raw(
            &ctx,
            "bedrock",
            RawHttpRequest {
                method: Method::POST,
                relative_path: "/rerank".into(),
                headers: vec![],
                body: Some(b"{}".to_vec().into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&r_agent.body).unwrap()["plane"],
        "agent_runtime"
    );

    assert_eq!(runtime_captured.lock().unwrap().len(), 1);
    assert!(
        control_captured
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.target == "/foundation-models?byInferenceType=ON_DEMAND")
    );
    assert_eq!(agent_captured.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn local_runtimes_rerank_raw_transport_and_llamacpp_slots_and_router_fallback() {
    let (ollama_url, _) = spawn_mock_server(|req| {
        if req.target == "/api/tags" {
            return MockResp::json(200, json!({ "models": [{ "name": "llama3:8b" }] }));
        }
        MockResp::json(200, json!({ "ok": req.target }))
    });

    let (llama_router_url, _) = spawn_mock_server(|req| {
        if req.target == "/props" || req.target == "/slots" {
            return MockResp::text(404, "application/json", "{}");
        }
        if req.target == "/v1/models" {
            return MockResp::json(
                200,
                json!({
                    // llama.cpp reports the model's context as `meta.n_ctx_train`
                    // (`max_model_len` is vLLM's field).
                    "data": [{ "id": "qwen2.5-coder.gguf", "meta": { "n_ctx_train": 16384 } }]
                }),
            );
        }
        if req.target == "/v1/rerank" {
            return MockResp::json(
                200,
                json!({
                    "results": [{ "index": 1, "relevance_score": 0.95 }]
                }),
            );
        }
        if req.target == "/health" {
            return MockResp::json(200, json!({ "status": "ok" }));
        }
        MockResp::text(404, "application/json", "{}")
    });

    let (vllm_url, _) = spawn_mock_server(|req| {
        if req.target == "/v1/rerank" {
            return MockResp::json(
                200,
                json!({
                    "results": [{ "index": 0, "relevance_score": 0.88 }]
                }),
            );
        }
        if req.target == "/version" {
            return MockResp::json(200, json!({ "version": "0.8.0" }));
        }
        MockResp::text(404, "application/json", "{}")
    });

    let client = Client::builder()
        .with_ollama_trusted("ollama", &ollama_url, TrustedHostPolicy::localhost_only())
        .unwrap()
        .with_llamacpp_trusted(
            "llamacpp",
            &llama_router_url,
            TrustedHostPolicy::localhost_only(),
        )
        .unwrap()
        .with_vllm("vllm", &vllm_url, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .build();

    let ctx = CallContext::pinned("llamacpp", "bge-reranker");

    // llama.cpp multi-model router fallback when /props & /slots return 404
    let llama_models = client.list_models(&ctx, "llamacpp").await.unwrap();
    assert_eq!(llama_models.len(), 1);
    assert_eq!(llama_models[0].id, "qwen2.5-coder.gguf");
    assert_eq!(llama_models[0].context_window, Some(16384));

    // llama.cpp & vLLM rerank
    let llama_rerank = client
        .rerank(&ctx, {
            let mut req = RerankRequest::new("bge-reranker", "rust", vec!["a".into(), "b".into()]);
            req.top_n = Some(1);
            req
        })
        .await
        .unwrap();
    assert_eq!(llama_rerank.results[0].index, 1);

    let vllm_ctx = CallContext::pinned("vllm", "bge-reranker");
    let vllm_rerank = client
        .rerank(
            &vllm_ctx,
            RerankRequest::new("bge-reranker", "rust", vec!["a".into()]),
        )
        .await
        .unwrap();
    assert_eq!(vllm_rerank.results[0].index, 0);

    // Native RawTransport on Ollama, llama.cpp, and vLLM
    let ol_raw = client
        .send_raw(
            &ctx,
            "ollama",
            RawHttpRequest {
                method: Method::GET,
                relative_path: "/api/version".into(),
                headers: vec![],
                body: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&ol_raw.body).unwrap()["ok"],
        "/api/version"
    );

    let ll_raw = client
        .send_raw(
            &ctx,
            "llamacpp",
            RawHttpRequest {
                method: Method::GET,
                relative_path: "/health".into(),
                headers: vec![],
                body: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(ll_raw.status, 200);

    let vl_raw = client
        .send_raw(
            &vllm_ctx,
            "vllm",
            RawHttpRequest {
                method: Method::GET,
                relative_path: "/version".into(),
                headers: vec![],
                body: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(vl_raw.status, 200);
}

#[test]
fn together_and_fireworks_presets_wire_rerank_and_discovery() {
    let client = Client::builder()
        .with_provider("together", Provider::TOGETHER, "tg-key")
        .unwrap()
        .with_provider("fireworks", Provider::FIREWORKS, "fw-key")
        .unwrap()
        .build();

    let tg = &client.endpoints()["together"];
    assert!(tg.chat.is_some());
    assert!(tg.embeddings.is_some());
    assert!(tg.batch.is_some());
    assert!(tg.rerank.is_some());
    assert!(tg.discovery.is_some());

    let fw = &client.endpoints()["fireworks"];
    assert!(fw.chat.is_some());
    assert!(fw.embeddings.is_some());
    assert!(fw.batch.is_some());
    assert!(fw.rerank.is_some());
    assert!(fw.discovery.is_some());
}

#[tokio::test]
async fn an_injected_http_transport_carries_every_endpoint_registered_after_it() {
    let (url, captured) = spawn_mock_server(|_| MockResp::json(200, json!({ "data": [] })));
    let mut headers = http::HeaderMap::new();
    headers.insert("x-app-client", "shared".parse().unwrap());
    let reqwest_client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .default_headers(headers)
        .build()
        .unwrap();
    let client = Client::builder()
        .with_http_transport(HttpTransport::from_reqwest(reqwest_client))
        .with_provider("a", Provider::openai_compatible(format!("{url}/v1")), "k")
        .unwrap()
        .with_provider("b", Provider::ANTHROPIC.at(&url), "k")
        .unwrap()
        .build();
    for endpoint in ["a", "b"] {
        let ctx = CallContext::pinned(endpoint, "");
        client.list_models(&ctx, endpoint).await.unwrap();
    }
    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert!(
        reqs.iter()
            .all(|r| r.headers.get("x-app-client").map(String::as_str) == Some("shared"))
    );
}
