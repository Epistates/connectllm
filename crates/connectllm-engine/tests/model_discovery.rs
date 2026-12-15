mod common;

use common::{MockResp, spawn_mock_server};
use connectllm_core::{
    CallContext, ChatRequest, DiscoveredModel, LlmError, LocalModelInstance, Message,
    ModelDiscovery, RawHttpRequest, ResponseFormat, SmartStrategy, ToolDefinition,
    TrustedHostPolicy,
};
use connectllm_engine::Client;
use connectllm_engine::Provider;
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::protocols::AnthropicAdapter;
use connectllm_engine::protocols::BedrockConverseAdapter;
use connectllm_engine::protocols::GeminiAdapter;
use connectllm_engine::protocols::VertexAdapter;
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use http::Method;
use serde_json::{Value, json};
use std::net::TcpListener;
use std::sync::Arc;

#[tokio::test]
async fn openai_groq_together_fireworks_and_azure_discovery() {
    let (url, captured) = spawn_mock_server(|req| {
        if req
            .target
            .starts_with("/openai/models?api-version=2024-10-21")
        {
            return MockResp::json(
                200,
                json!({
                    "data": [
                        {
                            "id": "gpt-4o",
                            "capabilities": { "chat_completion": true, "embeddings": false }
                        },
                        {
                            "id": "text-embedding-3-large",
                            "capabilities": { "chat_completion": false, "embeddings": true }
                        }
                    ]
                }),
            );
        }
        if req.target.starts_with("/together/models") {
            return MockResp::json(
                200,
                json!([
                    {
                        "id": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                        "display_name": "Llama 3.3 70B",
                        "type": "chat",
                        "context_length": 131072,
                        "organization": "meta"
                    },
                    {
                        "id": "BAAI/bge-large-en-v1.5",
                        "type": "embedding",
                        "context_length": 512
                    },
                    {
                        "id": "black-forest-labs/FLUX.1-schnell",
                        "type": "image"
                    }
                ]),
            );
        }
        if req.target == "/v1/models" {
            return MockResp::json(
                200,
                json!({
                    "data": [
                        {
                            "id": "gpt-5.4-mini",
                            "owned_by": "openai",
                            "created": 1760000000
                        },
                        {
                            "id": "whisper-1",
                            "owned_by": "openai"
                        },
                        {
                            "id": "text-embedding-3-small",
                            "owned_by": "openai"
                        },
                        {
                            "id": "llama-3.3-70b-versatile",
                            "owned_by": "groq",
                            "active": true,
                            "context_window": 131072,
                            "max_completion_tokens": 32768
                        },
                        {
                            "id": "retired-model",
                            "active": false
                        }
                    ]
                }),
            );
        }
        if req.target.starts_with("/fw/models") {
            return MockResp::json(
                200,
                json!({
                    "data": [
                        {
                            "id": "accounts/fireworks/models/deepseek-v3",
                            "owned_by": "fireworks",
                            "context_length": 65536,
                            "supports_chat": true,
                            "supports_tools": true
                        }
                    ]
                }),
            );
        }
        MockResp::text(404, "application/json", "{}")
    });

    let client = Client::builder()
        .with_provider(
            "openai",
            Provider::openai_compatible(format!("{url}/v1")),
            "sk-test",
        )
        .unwrap()
        .with_provider(
            "together",
            Provider::openai_compatible(format!("{url}/together")),
            "sk-test",
        )
        .unwrap()
        .with_provider(
            "fireworks",
            Provider::openai_compatible(format!("{url}/fw")),
            "sk-test",
        )
        .unwrap()
        .with_azure_openai_api_key("azure", &url, "my-gpt4o-deploy", "2024-10-21", "az-key")
        .unwrap()
        .build();

    let ctx = CallContext::smart(SmartStrategy::Fastest);

    let openai_models = client.list_models(&ctx, "openai").await.unwrap();
    assert!(!openai_models.iter().any(|m| m.id == "retired-model"));
    let gpt = openai_models
        .iter()
        .find(|m| m.id == "gpt-5.4-mini")
        .unwrap();
    assert!(gpt.supports_chat);
    assert!(!gpt.supports_embeddings);
    // Catalog enrichment filled context_window from builtin catalog
    assert!(gpt.context_window.is_some());
    assert_eq!(gpt.supports_tools, Some(true));
    let whisper = openai_models.iter().find(|m| m.id == "whisper-1").unwrap();
    assert!(!whisper.supports_chat);
    let embed = openai_models
        .iter()
        .find(|m| m.id == "text-embedding-3-small")
        .unwrap();
    assert!(!embed.supports_chat);
    assert!(embed.supports_embeddings);
    let groq = openai_models
        .iter()
        .find(|m| m.id == "llama-3.3-70b-versatile")
        .unwrap();
    assert_eq!(groq.context_window, Some(131072));
    assert_eq!(groq.max_output_tokens, Some(32768));

    let together_models = client.list_models(&ctx, "together").await.unwrap();
    assert_eq!(together_models.len(), 3);
    assert!(together_models[0].supports_chat);
    assert_eq!(together_models[0].owned_by.as_deref(), Some("meta"));
    assert!(together_models[1].supports_embeddings);
    assert!(!together_models[1].supports_chat);
    assert!(!together_models[2].supports_chat);

    let fw_models = client.list_models(&ctx, "fireworks").await.unwrap();
    assert_eq!(fw_models[0].context_window, Some(65536));
    assert_eq!(fw_models[0].supports_tools, Some(true));

    let az_models = client.list_models(&ctx, "azure").await.unwrap();
    assert_eq!(az_models[0].id, "my-gpt4o-deploy");
    assert!(az_models[0].supports_chat);
    assert!(
        az_models
            .iter()
            .any(|m| m.id == "gpt-4o" && m.supports_chat)
    );
    assert!(
        az_models
            .iter()
            .any(|m| m.id == "text-embedding-3-large" && m.supports_embeddings)
    );

    let reqs = captured.lock().unwrap();
    assert!(
        reqs.iter()
            .any(|r| r.target == "/openai/models?api-version=2024-10-21")
    );
}

#[tokio::test]
async fn anthropic_pagination_version_header_and_raw_transport() {
    let (url, captured) = spawn_mock_server(|req| {
        if req.target == "/v1/models?limit=100" {
            return MockResp::json(
                200,
                json!({
                    "data": [
                        {
                            "id": "claude-sonnet-4-6",
                            "display_name": "Claude Sonnet 4.6",
                            "created_at": "2026-02-19T00:00:00Z"
                        }
                    ],
                    "has_more": true,
                    "last_id": "claude-sonnet-4-6"
                }),
            );
        }
        if req.target == "/v1/models?limit=100&after_id=claude-sonnet-4-6" {
            return MockResp::json(
                200,
                json!({
                    "data": [
                        {
                            "id": "claude-haiku-4-5",
                            "display_name": "Claude Haiku 4.5",
                            "created_at": "2026-01-10T12:00:00Z"
                        }
                    ],
                    "has_more": false,
                    "last_id": "claude-haiku-4-5"
                }),
            );
        }
        if req.target == "/v1/raw-check" {
            return MockResp::json(200, json!({ "ok": true }));
        }
        MockResp::text(404, "application/json", "{}")
    });

    let client = Client::builder()
        .with_provider("anthropic", Provider::ANTHROPIC.at(&url), "ant-key")
        .unwrap()
        .build();
    let ctx = CallContext::pinned("anthropic", "");
    let models = client.list_models(&ctx, "anthropic").await.unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "claude-sonnet-4-6");
    assert_eq!(models[0].owned_by.as_deref(), Some("anthropic"));
    assert!(models[0].created_at.is_some());
    assert!(models[0].context_window.is_some());
    assert_eq!(models[1].id, "claude-haiku-4-5");

    // Verify raw_transport attaches anthropic-version automatically
    let raw_resp = client
        .send_raw(
            &ctx,
            "anthropic",
            RawHttpRequest {
                method: Method::GET,
                relative_path: "/v1/raw-check".into(),
                headers: vec![],
                body: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(raw_resp.status, 200);

    let reqs = captured.lock().unwrap();
    assert!(reqs.len() >= 3);
    for r in reqs.iter() {
        assert_eq!(
            r.headers.get("anthropic-version").map(String::as_str),
            Some("2023-06-01")
        );
    }
}

#[tokio::test]
async fn anthropic_repeated_cursor_guard_prevents_infinite_loop() {
    let (url, captured) = spawn_mock_server(|_req| {
        MockResp::json(
            200,
            json!({
                "data": [{ "id": "claude-sonnet-4-6" }],
                "has_more": true,
                "last_id": "stuck-cursor"
            }),
        )
    });
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = AnthropicAdapter::new(
        "anthropic",
        url,
        transport,
        Arc::new(NoAuthSigner::localhost()),
    );
    let ctx = CallContext::pinned("anthropic", "");
    let models = adapter.list_models(&ctx).await.unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(captured.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn gemini_pagination_prefix_strip_and_capabilities() {
    let (url, _captured) = spawn_mock_server(|req| {
        if req.target == "/v1beta/models?pageSize=100" {
            return MockResp::json(
                200,
                json!({
                    "models": [
                        {
                            "name": "models/gemini-2.5-pro",
                            "displayName": "Gemini 2.5 Pro",
                            "inputTokenLimit": 1048576,
                            "outputTokenLimit": 65536,
                            "supportedGenerationMethods": ["generateContent", "countTokens"]
                        }
                    ],
                    "nextPageToken": "page2"
                }),
            );
        }
        if req.target == "/v1beta/models?pageSize=100&pageToken=page2" {
            return MockResp::json(
                200,
                json!({
                    "models": [
                        {
                            "name": "models/text-embedding-004",
                            "displayName": "Text Embedding 004",
                            "inputTokenLimit": 2048,
                            "supportedGenerationMethods": ["embedContent"]
                        }
                    ]
                }),
            );
        }
        MockResp::text(404, "application/json", "{}")
    });

    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = GeminiAdapter::new(
        "gemini",
        format!("{url}/v1beta"),
        transport,
        Arc::new(NoAuthSigner::localhost()),
    );
    let ctx = CallContext::pinned("gemini", "");
    let models = adapter.list_models(&ctx).await.unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "gemini-2.5-pro");
    assert_eq!(models[0].context_window, Some(1048576));
    assert_eq!(models[0].max_output_tokens, Some(65536));
    assert!(models[0].supports_chat);
    assert!(!models[0].supports_embeddings);
    assert_eq!(models[1].id, "text-embedding-004");
    assert!(!models[1].supports_chat);
    assert!(models[1].supports_embeddings);
}

#[tokio::test]
async fn bedrock_uses_control_plane_merges_and_tolerates_partial_403() {
    let (runtime_url, runtime_captured) = spawn_mock_server(|_req| {
        MockResp::text(
            500,
            "application/json",
            r#"{"message":"runtime should not be called for discovery"}"#,
        )
    });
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
                            "outputModalities": ["TEXT"],
                            "modelLifecycle": { "status": "ACTIVE" }
                        },
                        {
                            "modelId": "anthropic.claude-v2",
                            "modelName": "Claude 2",
                            "providerName": "Anthropic",
                            "modelLifecycle": { "status": "LEGACY" }
                        }
                    ]
                }),
            );
        }
        if req.target.starts_with("/inference-profiles") {
            return MockResp::json(
                200,
                json!({
                    "inferenceProfileSummaries": [
                        {
                            "inferenceProfileId": "us.anthropic.claude-sonnet-4-20250514-v1:0",
                            "inferenceProfileName": "US Claude Sonnet 4",
                            "status": "ACTIVE",
                            "type": "SYSTEM_DEFINED"
                        }
                    ]
                }),
            );
        }
        MockResp::text(404, "application/json", "{}")
    });

    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        transport.clone(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_urls(&runtime_url, &control_url);

    let ctx = CallContext::pinned("bedrock", "");
    let models = adapter.list_models(&ctx).await.unwrap();
    assert!(runtime_captured.lock().unwrap().is_empty());
    assert_eq!(control_captured.lock().unwrap().len(), 2);
    assert_eq!(models.len(), 2);
    // Inference profile appears first
    assert_eq!(models[0].id, "us.anthropic.claude-sonnet-4-20250514-v1:0");
    assert!(models[0].is_inference_profile);
    assert_eq!(models[0].owned_by.as_deref(), Some("anthropic"));
    // Active foundation model appears, LEGACY is filtered
    assert_eq!(models[1].id, "anthropic.claude-sonnet-4-20250514-v1:0");
    assert!(!models[1].is_inference_profile);

    // Partial-403 resilience: inference-profiles returns 403, foundation-models returns 200
    let (partial_ctrl, _) = spawn_mock_server(|req| {
        if req.target.starts_with("/inference-profiles") {
            return MockResp::text(
                403,
                "application/json",
                r#"{"message":"AccessDeniedException"}"#,
            );
        }
        MockResp::json(
            200,
            json!({
                "modelSummaries": [
                    {
                        "modelId": "amazon.nova-pro-v1:0",
                        "modelName": "Nova Pro",
                        "providerName": "Amazon"
                    }
                ]
            }),
        )
    });
    let partial_adapter = BedrockConverseAdapter::new(
        "bedrock-partial",
        "us-east-1",
        transport,
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_urls(&runtime_url, &partial_ctrl);
    let partial_models = partial_adapter.list_models(&ctx).await.unwrap();
    assert_eq!(partial_models.len(), 1);
    assert_eq!(partial_models[0].id, "amazon.nova-pro-v1:0");
}

#[tokio::test]
async fn vertex_publisher_models_pagination_and_short_id() {
    let (url, captured) = spawn_mock_server(|req| {
        if req.target == "/v1beta1/publishers/google/models?pageSize=100" {
            return MockResp::json(
                200,
                json!({
                    "publisherModels": [
                        {
                            "name": "publishers/google/models/gemini-2.5-pro",
                            "versionId": "001"
                        }
                    ],
                    "nextPageToken": "v2"
                }),
            );
        }
        if req.target == "/v1beta1/publishers/google/models?pageSize=100&pageToken=v2" {
            return MockResp::json(
                200,
                json!({
                    "publisherModels": [
                        {
                            "name": "publishers/google/models/text-embedding-005",
                            "versionId": "001"
                        }
                    ]
                }),
            );
        }
        MockResp::text(404, "application/json", "{}")
    });

    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = VertexAdapter::new(
        "vertex",
        "my-proj",
        "global",
        transport,
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_url(&url);

    let ctx = CallContext::pinned("vertex", "");
    let models = adapter.list_models(&ctx).await.unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "gemini-2.5-pro");
    assert!(models[0].supports_chat);
    assert_eq!(models[1].id, "text-embedding-005");
    assert!(models[1].supports_embeddings);
    assert_eq!(captured.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn client_list_all_models_isolates_failures_and_lmstudio_routes_tools() {
    let (lms_url, lms_captured) = spawn_mock_server(|req| {
        if req.target == "/api/v1/models" {
            return MockResp::json(
                200,
                json!({
                    "models": [
                        {
                            "key": "qwen/qwen3-32b",
                            "quantization": { "name": "Q4_K_M" },
                            "loaded_instances": [{ "config": { "context_length": 32768 } }]
                        }
                    ]
                }),
            );
        }
        if req.target == "/v1/chat/completions" {
            return MockResp::json(
                200,
                json!({
                    "id": "chatcmpl-1",
                    "model": "qwen/qwen3-32b",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "ok-via-openai-compat" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 2 }
                }),
            );
        }
        if req.target == "/api/v1/chat" {
            return MockResp::json(
                200,
                json!({
                    "model_instance_id": "qwen/qwen3-32b",
                    "output": [{ "type": "message", "content": "ok-via-native" }],
                    "stats": { "input_tokens": 5, "total_output_tokens": 2 }
                }),
            );
        }
        MockResp::text(404, "application/json", "{}")
    });

    // Bind and immediately drop a listener to guarantee an unreachable local port
    let dead_port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };

    let client = Client::builder()
        .with_lmstudio_trusted("lmstudio", &lms_url, TrustedHostPolicy::localhost_only())
        .unwrap()
        .with_ollama_trusted(
            "dead-ollama",
            format!("http://127.0.0.1:{dead_port}"),
            TrustedHostPolicy::localhost_only(),
        )
        .unwrap()
        .with_rerank(
            "rerank-only",
            &lms_url,
            None,
            Arc::new(NoAuthSigner::localhost()),
        )
        .unwrap()
        .build();

    let ctx = CallContext::smart(SmartStrategy::Fastest);
    let all = client.list_all_models(&ctx).await;
    // Rerank-only endpoint is skipped cleanly
    assert!(!all.contains_key("rerank-only"));
    // Unreachable Ollama returns Err without failing LM Studio
    assert!(all.get("dead-ollama").unwrap().is_err());
    let lms_models = all.get("lmstudio").unwrap().as_ref().unwrap();
    assert_eq!(lms_models.len(), 1);
    assert_eq!(lms_models[0].id, "qwen/qwen3-32b");
    assert_eq!(lms_models[0].loaded, Some(true));
    assert_eq!(lms_models[0].quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(lms_models[0].context_window, Some(32768));

    // Verify LM Studio chat routing: tools -> /v1/chat/completions, plain -> /api/v1/chat
    let pinned = CallContext::pinned("lmstudio", "qwen/qwen3-32b");
    let plain_resp = client
        .chat(
            &pinned,
            ChatRequest::new("qwen/qwen3-32b", vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    assert_eq!(plain_resp.text(), "ok-via-native");

    let mut tool_req = ChatRequest::new("qwen/qwen3-32b", vec![Message::user("hi")]);
    tool_req.tools.push({
        let mut tool = ToolDefinition::new("lookup", json!({"type": "object"}));
        tool.description = Some("lookup tool".into());
        tool
    });
    let tool_resp = client.chat(&pinned, tool_req).await.unwrap();
    assert_eq!(tool_resp.text(), "ok-via-openai-compat");

    let mut schema_req = ChatRequest::new("qwen/qwen3-32b", vec![Message::user("hi")]);
    schema_req.response_format = Some(ResponseFormat::JsonSchema {
        name: "out".into(),
        description: None,
        schema: json!({"type": "object"}),
        strict: true,
    });
    let schema_resp = client.chat(&pinned, schema_req).await.unwrap();
    assert_eq!(schema_resp.text(), "ok-via-openai-compat");

    let reqs = lms_captured.lock().unwrap();
    assert!(reqs.iter().any(|r| r.target == "/api/v1/chat"));
    assert_eq!(
        reqs.iter()
            .filter(|r| r.target == "/v1/chat/completions")
            .count(),
        2
    );
}

#[test]
fn discovered_model_from_local_preserves_fields_and_embed_flags() {
    let mut chat_inst = LocalModelInstance::default();
    chat_inst.id = "llama3.3:8b".into();
    chat_inst.loaded = true;
    chat_inst.quantization = Some("Q4_K_M".into());
    chat_inst.active_context_window = Some(8192);
    chat_inst.vram_used_bytes = Some(5_000_000_000);
    chat_inst.queue_depth = Some(2);
    let d_chat = DiscoveredModel::from_local(chat_inst);
    assert!(d_chat.supports_chat);
    assert!(!d_chat.supports_embeddings);
    assert_eq!(d_chat.loaded, Some(true));
    assert_eq!(d_chat.quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(d_chat.context_window, Some(8192));
    assert_eq!(d_chat.vram_used_bytes, Some(5_000_000_000));
    assert_eq!(d_chat.queue_depth, Some(2));

    let mut embed_inst = LocalModelInstance::default();
    embed_inst.id = "nomic-embed-text:latest".into();
    let d_embed = DiscoveredModel::from_local(embed_inst);
    assert!(!d_embed.supports_chat);
    assert!(d_embed.supports_embeddings);
    assert_eq!(d_embed.loaded, Some(false));
}

#[allow(dead_code)]
fn _assert_types(_: Value, _: Method, _: LlmError) {}
