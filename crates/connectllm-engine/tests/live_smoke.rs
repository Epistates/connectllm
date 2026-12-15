//! Skippable live provider smoke tests.
//!
//! All tests in this suite are marked `#[ignore]` and skip cleanly when their
//! required credentials or local runtime URLs are unset:
//!
//! ```sh
//! OPENAI_API_KEY=sk-... cargo test -p connectllm-engine --test live_smoke -- --ignored --nocapture
//! ```

use connectllm_core::{
    CallContext, ChatRequest, Message, ReasoningConfig, ReasoningEffort, RerankRequest,
    StreamAccumulator, StreamEvent, ToolChoice, ToolDefinition, TrustedHostPolicy,
};
use connectllm_engine::Client;
use connectllm_engine::Provider;
use connectllm_engine::auth::{BearerAuthSigner, DynamicTokenSigner, HeaderAuthSigner};
use connectllm_engine::cloud_auth::{AwsSigV4Signer, DefaultAwsCredentials, GcpAdcTokenSource};
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use futures_util::StreamExt;
use std::sync::Arc;

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

#[tokio::test]
#[ignore = "requires live OPENAI_API_KEY; skips cleanly if unset"]
async fn live_openai_responses_chat() {
    let Some(api_key) = non_empty_env("OPENAI_API_KEY") else {
        eprintln!("SKIP: OPENAI_API_KEY not set");
        return;
    };
    let model = non_empty_env("CONNECTLLM_OPENAI_MODEL").unwrap_or_else(|| "gpt-5.4-mini".into());
    let signer = Arc::new(BearerAuthSigner::new(
        api_key,
        TrustedHostPolicy::https_hosts(["api.openai.com"]),
    ));
    let client = Client::builder()
        .with_openai_responses("openai", "https://api.openai.com/v1", signer)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("openai", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live OpenAI responses");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live OPENAI_API_KEY; skips cleanly if unset"]
async fn live_openai_chat_stream() {
    let Some(api_key) = non_empty_env("OPENAI_API_KEY") else {
        eprintln!("SKIP: OPENAI_API_KEY not set");
        return;
    };
    let model = non_empty_env("CONNECTLLM_OPENAI_MODEL").unwrap_or_else(|| "gpt-5.4-mini".into());
    let signer = Arc::new(BearerAuthSigner::new(
        api_key,
        TrustedHostPolicy::https_hosts(["api.openai.com"]),
    ));
    let client = Client::builder()
        .with_openai_chat("openai-chat", "https://api.openai.com/v1", signer)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("openai-chat", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Say hi")])
        .with_max_output_tokens(16);
    let mut stream = client.chat_stream(&ctx, req).await.expect("open stream");
    let mut saw_end = false;
    while let Some(ev) = stream.next().await {
        if let StreamEvent::MessageEnd { .. } = ev.expect("stream chunk") {
            saw_end = true;
        }
    }
    assert!(saw_end);
}

#[tokio::test]
#[ignore = "requires live ANTHROPIC_API_KEY; skips cleanly if unset"]
async fn live_anthropic_messages_chat() {
    let Some(api_key) = non_empty_env("ANTHROPIC_API_KEY") else {
        eprintln!("SKIP: ANTHROPIC_API_KEY not set");
        return;
    };
    let model = non_empty_env("CONNECTLLM_ANTHROPIC_MODEL")
        .unwrap_or_else(|| "claude-haiku-4-5-20251001".into());
    let signer = Arc::new(
        HeaderAuthSigner::new(
            "x-api-key",
            api_key,
            TrustedHostPolicy::https_hosts(["api.anthropic.com"]),
        )
        .expect("header signer"),
    );
    let client = Client::builder()
        .with_anthropic("anthropic", "https://api.anthropic.com", signer)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("anthropic", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live Anthropic chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live GEMINI_API_KEY; skips cleanly if unset"]
async fn live_gemini_generate_chat() {
    let Some(api_key) = non_empty_env("GEMINI_API_KEY") else {
        eprintln!("SKIP: GEMINI_API_KEY not set");
        return;
    };
    let model =
        non_empty_env("CONNECTLLM_GEMINI_MODEL").unwrap_or_else(|| "gemini-2.5-flash".into());
    let signer = Arc::new(
        HeaderAuthSigner::new(
            "x-goog-api-key",
            api_key,
            TrustedHostPolicy::https_hosts(["generativelanguage.googleapis.com"]),
        )
        .expect("header signer"),
    );
    let client = Client::builder()
        .with_gemini(
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta",
            signer,
        )
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("gemini", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live Gemini chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live AWS credentials and CONNECTLLM_BEDROCK_MODEL; skips cleanly if unset"]
async fn live_bedrock_converse_chat() {
    let (Some(_), Some(_), Some(model)) = (
        non_empty_env("AWS_ACCESS_KEY_ID"),
        non_empty_env("AWS_SECRET_ACCESS_KEY"),
        non_empty_env("CONNECTLLM_BEDROCK_MODEL"),
    ) else {
        eprintln!("SKIP: AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY/CONNECTLLM_BEDROCK_MODEL not set");
        return;
    };
    let region = non_empty_env("AWS_REGION").unwrap_or_else(|| "us-east-1".into());
    let transport = HttpTransport::new(TransportConfig::default()).expect("transport");
    let signer = Arc::new(AwsSigV4Signer::bedrock(
        region.clone(),
        Arc::new(DefaultAwsCredentials::new().with_transport(transport)),
    ));
    let client = Client::builder()
        .with_bedrock("bedrock", region, signer, None, None)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("bedrock", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live Bedrock chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live GCP token/ADC and VERTEX_PROJECT; skips cleanly if unset"]
async fn live_vertex_generate_chat() {
    let has_auth = non_empty_env("GOOGLE_OAUTH_ACCESS_TOKEN").is_some()
        || non_empty_env("GOOGLE_APPLICATION_CREDENTIALS").is_some();
    let Some(project) = non_empty_env("VERTEX_PROJECT") else {
        eprintln!("SKIP: VERTEX_PROJECT not set");
        return;
    };
    if !has_auth {
        eprintln!("SKIP: GOOGLE_OAUTH_ACCESS_TOKEN/GOOGLE_APPLICATION_CREDENTIALS not set");
        return;
    }
    let location = non_empty_env("VERTEX_LOCATION").unwrap_or_else(|| "us-central1".into());
    let model =
        non_empty_env("CONNECTLLM_VERTEX_MODEL").unwrap_or_else(|| "gemini-2.5-flash".into());
    let transport = HttpTransport::new(TransportConfig::default()).expect("transport");
    let host = format!("{location}-aiplatform.googleapis.com");
    let signer = Arc::new(DynamicTokenSigner::bearer(
        Arc::new(GcpAdcTokenSource::new(transport)),
        TrustedHostPolicy::https_hosts([host]),
    ));
    let client = Client::builder()
        .with_vertex("vertex", project, location, signer, None)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("vertex", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live Vertex chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live AZURE_OPENAI_ENDPOINT/DEPLOYMENT/API_KEY; skips cleanly if unset"]
async fn live_azure_openai_chat() {
    let (Some(endpoint), Some(deployment), Some(api_key)) = (
        non_empty_env("AZURE_OPENAI_ENDPOINT"),
        non_empty_env("AZURE_OPENAI_DEPLOYMENT"),
        non_empty_env("AZURE_OPENAI_API_KEY"),
    ) else {
        eprintln!("SKIP: AZURE_OPENAI_* env vars not set");
        return;
    };
    let parsed = url::Url::parse(&endpoint).expect("valid azure url");
    let host = parsed.host_str().expect("azure host").to_string();
    let signer = Arc::new(
        HeaderAuthSigner::new("api-key", api_key, TrustedHostPolicy::https_hosts([host]))
            .expect("header signer"),
    );
    // The v1 API unless a dated `api-version` asks for the legacy deployments API.
    let builder = Client::builder();
    let builder = match non_empty_env("AZURE_OPENAI_API_VERSION") {
        Some(api_version) => {
            builder.with_azure_openai("azure", endpoint, deployment.clone(), api_version, signer)
        }
        None => builder.with_azure_openai_v1("azure", endpoint, None, signer),
    };
    let client = builder.expect("build client").build();
    let ctx = CallContext::pinned("azure", &deployment);
    let req = connectllm_core::ChatRequest::new(deployment, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client
        .chat(&ctx, req)
        .await
        .expect("live Azure OpenAI chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live GROQ_API_KEY; skips cleanly if unset"]
async fn live_groq_compat_chat() {
    let Some(api_key) = non_empty_env("GROQ_API_KEY") else {
        eprintln!("SKIP: GROQ_API_KEY not set");
        return;
    };
    let model =
        non_empty_env("CONNECTLLM_GROQ_MODEL").unwrap_or_else(|| "llama-3.3-70b-versatile".into());
    let client = Client::builder()
        .with_provider("groq", Provider::GROQ, api_key)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("groq", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live Groq chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live DEEPSEEK_API_KEY; skips cleanly if unset"]
async fn live_deepseek_compat_chat() {
    let Some(api_key) = non_empty_env("DEEPSEEK_API_KEY") else {
        eprintln!("SKIP: DEEPSEEK_API_KEY not set");
        return;
    };
    let model =
        non_empty_env("CONNECTLLM_DEEPSEEK_MODEL").unwrap_or_else(|| "deepseek-flash".into());
    let client = Client::builder()
        .with_provider("deepseek", Provider::DEEPSEEK, api_key)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("deepseek", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live DeepSeek chat");
    assert!(!resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live COHERE_API_KEY or RERANK_BASE_URL/RERANK_API_KEY; skips cleanly if unset"]
async fn live_rerank_cohere_or_compat() {
    let (base_url, api_key, model) = if let Some(key) = non_empty_env("COHERE_API_KEY") {
        (
            "https://api.cohere.com/v2".to_string(),
            key,
            non_empty_env("CONNECTLLM_RERANK_MODEL").unwrap_or_else(|| "rerank-v3.5".into()),
        )
    } else if let (Some(url), Some(key)) = (
        non_empty_env("RERANK_BASE_URL"),
        non_empty_env("RERANK_API_KEY"),
    ) {
        (
            url,
            key,
            non_empty_env("CONNECTLLM_RERANK_MODEL").unwrap_or_else(|| "rerank-v3.5".into()),
        )
    } else {
        eprintln!("SKIP: COHERE_API_KEY or RERANK_BASE_URL/RERANK_API_KEY not set");
        return;
    };
    let parsed = url::Url::parse(&base_url).expect("valid rerank url");
    let host = parsed.host_str().expect("rerank host").to_string();
    let signer = Arc::new(BearerAuthSigner::new(
        api_key,
        TrustedHostPolicy::https_hosts([host]),
    ));
    let client = Client::builder()
        .with_rerank("rerank", base_url, None, signer)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("rerank", &model);
    let req = RerankRequest::new(
        model,
        "rust systems programming",
        vec![
            "Baking sourdough bread".into(),
            "Zero-cost abstractions in Rust".into(),
        ],
    );
    let resp = client.rerank(&ctx, req).await.expect("live rerank");
    assert!(!resp.results.is_empty());
}

#[tokio::test]
#[ignore = "requires live local OLLAMA_URL; skips cleanly if unset"]
async fn live_ollama_local_chat() {
    let Some(base_url) = non_empty_env("OLLAMA_URL") else {
        eprintln!("SKIP: OLLAMA_URL not set");
        return;
    };
    let model = non_empty_env("CONNECTLLM_OLLAMA_MODEL").unwrap_or_else(|| "qwen3:8b".into());
    let client = Client::builder()
        .with_ollama("ollama", base_url)
        .expect("build client")
        .build();
    let ctx = CallContext::pinned("ollama", &model);
    let req = connectllm_core::ChatRequest::new(model, vec![Message::user("Reply with: OK")])
        .with_max_output_tokens(16);
    let resp = client.chat(&ctx, req).await.expect("live Ollama chat");
    assert!(!resp.text().trim().is_empty());
}

async fn lmstudio_test_setup() -> Option<(String, String)> {
    let base_url = non_empty_env("LMSTUDIO_URL")?
        .trim_end_matches('/')
        .to_string();
    if let Some(model) = non_empty_env("CONNECTLLM_LMSTUDIO_MODEL") {
        return Some((base_url, model));
    }
    let client = Client::builder()
        .with_lmstudio("lmstudio", &base_url)
        .expect("build lmstudio discovery client")
        .build();
    let ctx = CallContext::pinned("lmstudio", "");
    let model = client
        .list_local_models(&ctx, "lmstudio")
        .await
        .ok()
        .and_then(|models| models.into_iter().find(|m| m.loaded).map(|m| m.id))
        .unwrap_or_else(|| "qwen3.5-0.8b-weight-space-programming".into());
    Some((base_url, model))
}

fn lmstudio_rhyme_request(model: &str) -> ChatRequest {
    ChatRequest::new(model, vec![Message::user("What is your favorite color?")])
        .with_system("You answer only in rhymes.")
        .with_max_output_tokens(128)
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(ReasoningEffort::None);
            reasoning
        })
}

#[tokio::test]
#[ignore = "requires live local LMSTUDIO_URL; skips cleanly if unset"]
async fn live_lmstudio_native_api() {
    let Some((base_url, model)) = lmstudio_test_setup().await else {
        eprintln!("SKIP: LMSTUDIO_URL not set");
        return;
    };
    let client = Client::builder()
        .with_lmstudio("lmstudio", &base_url)
        .expect("build lmstudio client")
        .build();

    let ctx = CallContext::pinned("lmstudio", &model);
    let models = client
        .list_local_models(&ctx, "lmstudio")
        .await
        .expect("list LM Studio models");
    assert!(
        models.iter().any(|m| m.loaded),
        "expected at least one loaded LM Studio model"
    );

    // Non-streaming /api/v1/chat
    let resp = client
        .chat(&ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("live LM Studio native chat");
    assert_eq!(resp.meta.resolved_protocol, "lmstudio_native");
    assert!(!resp.text().trim().is_empty());
    let first_resp_id = resp
        .meta
        .provider_response_id
        .clone()
        .expect("LM Studio native response_id");

    // Stateful follow-up via previous_response_id
    let followup_req = ChatRequest::new(&model, vec![Message::user("Name one sky color.")])
        .with_previous_response_id(first_resp_id)
        .with_max_output_tokens(64)
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(ReasoningEffort::None);
            reasoning
        });
    let followup = client
        .chat(&ctx, followup_req)
        .await
        .expect("live LM Studio stateful followup");
    assert!(!followup.text().trim().is_empty());

    // Streaming /api/v1/chat
    let mut stream = client
        .chat_stream(&ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("open LM Studio native stream");
    let mut acc = StreamAccumulator::new();
    let mut saw_end = false;
    while let Some(ev) = stream.next().await {
        let ev = ev.expect("LM Studio native stream chunk");
        if matches!(ev, StreamEvent::MessageEnd { .. }) {
            saw_end = true;
        }
        acc.push(&ev);
    }
    assert!(saw_end);
    let final_resp = acc.finish();
    assert_eq!(final_resp.meta.resolved_protocol, "lmstudio_native");
    assert!(!final_resp.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live local LMSTUDIO_URL; skips cleanly if unset"]
async fn live_lmstudio_openai_compat_api() {
    let Some((base_url, model)) = lmstudio_test_setup().await else {
        eprintln!("SKIP: LMSTUDIO_URL not set");
        return;
    };
    let v1_url = format!("{base_url}/v1");
    let client = Client::builder()
        .with_provider(
            "lmstudio-openai",
            Provider::openai_compatible(&v1_url),
            "lm-studio",
        )
        .expect("build openai compat client")
        .with_provider(
            "lmstudio-responses",
            Provider::OPENAI.at(&v1_url),
            "lm-studio",
        )
        .expect("build openai responses compat client")
        .build();

    // /v1/chat/completions non-streaming
    let chat_ctx = CallContext::pinned("lmstudio-openai", &model);
    let resp = client
        .chat(&chat_ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("live LM Studio OpenAI chat");
    assert!(!resp.text().trim().is_empty());

    // /v1/chat/completions streaming
    let mut stream = client
        .chat_stream(&chat_ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("open LM Studio OpenAI chat stream");
    let mut acc = StreamAccumulator::new();
    let mut saw_end = false;
    while let Some(ev) = stream.next().await {
        let ev = ev.expect("LM Studio OpenAI stream chunk");
        if matches!(ev, StreamEvent::MessageEnd { .. }) {
            saw_end = true;
        }
        acc.push(&ev);
    }
    assert!(saw_end);
    assert!(!acc.finish().text().trim().is_empty());

    // /v1/responses non-streaming
    let responses_ctx = CallContext::pinned("lmstudio-responses", &model);
    let resp2 = client
        .chat(&responses_ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("live LM Studio OpenAI responses");
    assert!(!resp2.text().trim().is_empty());

    // /v1/responses multi-turn tool calling
    let mut weather_tool = ToolDefinition::new(
        "get_current_weather",
        serde_json::json!({
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"]
                }
            },
            "required": ["location", "unit"]
        }),
    );
    weather_tool.description = Some("Get the current weather in a given location".into());
    let turn1_req = ChatRequest::new(
        &model,
        vec![Message::user("What is the weather like in Boston today?")],
    )
    .with_tools(vec![weather_tool.clone()])
    .with_tool_choice(ToolChoice::Auto)
    .with_max_output_tokens(128)
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::None);
        reasoning
    });
    let turn1 = client
        .chat(&responses_ctx, turn1_req)
        .await
        .expect("live LM Studio tool call turn 1");
    let calls = turn1.tool_uses();
    assert_eq!(calls.len(), 1, "expected tool call on turn 1");
    assert_eq!(calls[0].1, "get_current_weather");
    let call_id = calls[0].0.to_string();

    let turn2_req = ChatRequest::new(
        &model,
        vec![
            Message::user("What is the weather like in Boston today?"),
            turn1.message.clone(),
            Message::tool_result(
                call_id,
                serde_json::json!({
                    "location": "Boston, MA",
                    "temperature": 62,
                    "unit": "fahrenheit",
                    "conditions": "partly cloudy"
                })
                .to_string(),
            ),
        ],
    )
    .with_tools(vec![weather_tool])
    .with_tool_choice(ToolChoice::Auto)
    .with_max_output_tokens(128)
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::None);
        reasoning
    });
    let turn2 = client
        .chat(&responses_ctx, turn2_req)
        .await
        .expect("live LM Studio tool result turn 2");
    assert!(!turn2.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live local LMSTUDIO_URL; skips cleanly if unset"]
async fn live_lmstudio_anthropic_compat_api() {
    let Some((base_url, model)) = lmstudio_test_setup().await else {
        eprintln!("SKIP: LMSTUDIO_URL not set");
        return;
    };
    let client = Client::builder()
        .with_provider(
            "lmstudio-anthropic",
            Provider::ANTHROPIC.at(&base_url),
            "lm-studio",
        )
        .expect("build anthropic compat client")
        .build();

    let ctx = CallContext::pinned("lmstudio-anthropic", &model);
    let resp = client
        .chat(&ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("live LM Studio Anthropic chat");
    assert!(!resp.text().trim().is_empty());

    let mut stream = client
        .chat_stream(&ctx, lmstudio_rhyme_request(&model))
        .await
        .expect("open LM Studio Anthropic stream");
    let mut acc = StreamAccumulator::new();
    let mut saw_end = false;
    while let Some(ev) = stream.next().await {
        let ev = ev.expect("LM Studio Anthropic stream chunk");
        if matches!(ev, StreamEvent::MessageEnd { .. }) {
            saw_end = true;
        }
        acc.push(&ev);
    }
    assert!(saw_end);
    assert!(!acc.finish().text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires live provider API keys or local runtime env vars"]
async fn live_model_discovery_smoke() {
    let mut builder = Client::builder();
    let mut configured = Vec::new();

    if let Ok(key) = std::env::var("OPENAI_API_KEY")
        && !key.trim().is_empty()
    {
        builder = builder
            .with_provider("openai", Provider::OPENAI, key)
            .unwrap();
        configured.push("openai");
    }
    if let Ok(key) = std::env::var("ANTHROPIC_API_KEY")
        && !key.trim().is_empty()
    {
        builder = builder
            .with_provider("anthropic", Provider::ANTHROPIC, key)
            .unwrap();
        configured.push("anthropic");
    }
    if let Ok(key) = std::env::var("GEMINI_API_KEY")
        && !key.trim().is_empty()
    {
        builder = builder
            .with_provider("gemini", Provider::GEMINI, key)
            .unwrap();
        configured.push("gemini");
    }
    if let Ok(region) = std::env::var("AWS_REGION")
        && !region.trim().is_empty()
    {
        builder = builder.with_bedrock_default("bedrock", region).unwrap();
        configured.push("bedrock");
    }
    if let Ok(url) = std::env::var("OLLAMA_URL")
        && !url.trim().is_empty()
    {
        builder = builder.with_ollama("ollama", url).unwrap();
        configured.push("ollama");
    }
    if let Ok(url) = std::env::var("LMSTUDIO_URL")
        && !url.trim().is_empty()
    {
        builder = builder.with_lmstudio("lmstudio", url).unwrap();
        configured.push("lmstudio");
    }

    if configured.is_empty() {
        eprintln!("SKIP: no live provider env vars set");
        return;
    }

    let client = builder.build();
    let ctx = CallContext::smart(connectllm_core::SmartStrategy::Fastest);
    for ep in configured {
        let models = client
            .list_models(&ctx, ep)
            .await
            .unwrap_or_else(|e| panic!("live list_models failed for `{ep}`: {e}"));
        assert!(
            !models.is_empty(),
            "expected non-empty discovered models for `{ep}`"
        );
    }
}
