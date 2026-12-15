mod common;

use common::{MockHttpServer, MockResp};
use connectllm_core::{
    BoxFuture, CallContext, ChatRequest, LlmError, Message, ResponseMeta, SmartStrategy,
    TokenCountModel, TokenCountRequest, TokenCountResponse, TrustedHostPolicy, WireProtocol,
};
use connectllm_engine::Provider;
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::pii::PiiPolicy;
use connectllm_engine::{Client, EndpointEntry};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn client_count_tokens_e2e_http_routing_pii_cancel_and_unsupported() {
    let responses = [
        (200, r#"{"input_tokens":12}"#),
        (200, r#"{"totalTokens":25}"#),
        (200, r#"{"tokens":[1,2,3]}"#),
        (200, r#"{"count":8,"max_model_len":16384,"tokens":[9,8]}"#),
        (200, r#"{"tokens":[4,5]}"#),
    ];
    let server = MockHttpServer::start(move |_, i| {
        let (status, body) = &responses[i];
        MockResp::text(*status, "application/json", *body)
    });
    let base_url = server.base_url.clone();

    let local_signer = Arc::new(NoAuthSigner::with_policy(
        TrustedHostPolicy::localhost_only(),
    ));
    let client = Client::builder()
        .with_provider(
            "anthropic",
            Provider::ANTHROPIC.at(&base_url),
            "sk-ant-test",
        )
        .unwrap()
        .with_provider("gemini", Provider::GEMINI.at(&base_url), "AIza-test")
        .unwrap()
        .with_llamacpp("llamacpp", &base_url)
        .unwrap()
        .with_vllm("vllm", &base_url, local_signer.clone())
        .unwrap()
        .with_provider(
            "openai",
            Provider::openai_compatible(&base_url),
            "sk-openai-test",
        )
        .unwrap()
        .with_pii_policy(PiiPolicy::PinToLocalOnly)
        .build();

    assert!(client.supports_token_counting("anthropic"));
    assert!(client.supports_token_counting("gemini"));
    assert!(client.supports_token_counting("llamacpp"));
    assert!(client.supports_token_counting("vllm"));
    assert!(!client.supports_token_counting("openai"));

    // 1. Anthropic pinned
    let ant_resp = client
        .count_tokens(
            &CallContext::pinned("anthropic", "claude-sonnet-4-6"),
            TokenCountRequest::from_text("ignored", "hello anthropic"),
        )
        .await
        .unwrap();
    assert_eq!(ant_resp.input_tokens, 12);

    // 2. Gemini pinned
    let gem_resp = client
        .count_tokens(
            &CallContext::pinned("gemini", "gemini-2.5-flash"),
            TokenCountRequest::from_text("ignored", "hello gemini"),
        )
        .await
        .unwrap();
    assert_eq!(gem_resp.input_tokens, 25);

    // 3. llama.cpp pinned
    let llama_resp = client
        .count_tokens(
            &CallContext::pinned("llamacpp", "qwen"),
            TokenCountRequest::from_text("ignored", "hello llama"),
        )
        .await
        .unwrap();
    assert_eq!(llama_resp.input_tokens, 3);
    assert_eq!(llama_resp.tokens, Some(vec![1, 2, 3]));

    // 4. vLLM pinned
    let vllm_resp = client
        .count_tokens(
            &CallContext::pinned("vllm", "Qwen/Qwen2.5-7B-Instruct"),
            TokenCountRequest::from_text("ignored", "hello vllm"),
        )
        .await
        .unwrap();
    assert_eq!(vllm_resp.input_tokens, 8);
    assert_eq!(vllm_resp.max_context_window, Some(16_384));

    // 5. Smart routing with PII pins to local endpoint (alphabetically "llamacpp" < "vllm")
    let pii_resp = client
        .count_tokens(
            &CallContext::smart(SmartStrategy::LocalFirst),
            TokenCountRequest::from_text("local-model", "my email is alice@example.com"),
        )
        .await
        .unwrap();
    assert_eq!(pii_resp.input_tokens, 2);

    // 6. Pinned cloud endpoint rejected when PII is present under PinToLocalOnly
    let pii_err = client
        .count_tokens(
            &CallContext::pinned("anthropic", "claude-sonnet-4-6"),
            TokenCountRequest::from_text("claude-sonnet-4-6", "contact alice@example.com"),
        )
        .await
        .unwrap_err();
    assert!(matches!(pii_err, LlmError::ContentFiltered { .. }));

    // 7. UnsupportedCapability on OpenAI endpoint
    let unsup_err = client
        .count_tokens(
            &CallContext::pinned("openai", "gpt-5.4-mini"),
            TokenCountRequest::from_text("gpt-5.4-mini", "hi"),
        )
        .await
        .unwrap_err();
    assert!(matches!(unsup_err, LlmError::UnsupportedCapability { .. }));

    // 8. Cancelled token returns Cancelled immediately
    let cancel = CancellationToken::new();
    cancel.cancel();
    let cancel_err = client
        .count_tokens(
            &CallContext::pinned("anthropic", "claude-sonnet-4-6").with_cancel(cancel),
            TokenCountRequest::from_text("claude-sonnet-4-6", "hi"),
        )
        .await
        .unwrap_err();
    assert!(matches!(cancel_err, LlmError::Cancelled));

    // 9. PiiPolicy::Block rejects PII before any routing
    let blocked_client = Client::builder()
        .register_endpoint(EndpointEntry::new("dummy", WireProtocol::AnthropicMessages))
        .with_pii_policy(PiiPolicy::Block)
        .build();
    let block_err = blocked_client
        .count_tokens(
            &CallContext::smart(SmartStrategy::LocalFirst),
            TokenCountRequest::from_text("m", "ssn 123-45-6789"),
        )
        .await
        .unwrap_err();
    assert!(matches!(block_err, LlmError::ContentFiltered { .. }));

    let reqs = server.requests.lock().unwrap();
    assert_eq!(reqs.len(), 5);
    assert_eq!(reqs[0].method, "POST");
    assert_eq!(reqs[0].target, "/v1/messages/count_tokens");
    assert_eq!(
        reqs[0].headers.get("x-api-key").map(String::as_str),
        Some("sk-ant-test")
    );
    assert_eq!(reqs[0].json()["model"], "claude-sonnet-4-6");

    assert_eq!(reqs[1].target, "/models/gemini-2.5-flash:countTokens");
    assert_eq!(
        reqs[1].headers.get("x-goog-api-key").map(String::as_str),
        Some("AIza-test")
    );

    assert_eq!(reqs[2].target, "/tokenize");
    assert_eq!(reqs[2].json()["content"], "hello llama");

    assert_eq!(reqs[3].target, "/tokenize");
    assert_eq!(reqs[3].json()["model"], "Qwen/Qwen2.5-7B-Instruct");
    assert_eq!(reqs[3].json()["prompt"], "hello vllm");

    assert_eq!(reqs[4].target, "/tokenize");
    assert_eq!(reqs[4].json()["content"], "my email is alice@example.com");
}

#[tokio::test]
async fn client_count_tokens_in_process_routing_fallback_and_builder_flags() {
    struct MockTokenCounter {
        endpoint: String,
        tokens: u64,
    }

    impl TokenCountModel for MockTokenCounter {
        fn count_tokens<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: TokenCountRequest,
        ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
            Box::pin(async move {
                Ok({
                    let mut resp = TokenCountResponse::default();
                    resp.input_tokens = self.tokens;
                    resp.max_context_window = Some(32_768);
                    resp.meta = {
                        let mut meta = ResponseMeta::default();
                        meta.resolved_endpoint = self.endpoint.clone();
                        meta.resolved_protocol = "mock".into();
                        meta.resolved_model = req.model;
                        meta
                    };
                    resp
                })
            })
        }
    }

    let mut cloud_ep = EndpointEntry::new("cloud-tc", WireProtocol::AnthropicMessages);
    cloud_ep.token_count = Some(Arc::new(MockTokenCounter {
        endpoint: "cloud-tc".into(),
        tokens: 100,
    }));

    let mut local_ep = EndpointEntry::new("local-tc", WireProtocol::LlamaCppNative);
    local_ep.local = true;
    local_ep.zdr = true;
    local_ep.token_count = Some(Arc::new(MockTokenCounter {
        endpoint: "local-tc".into(),
        tokens: 42,
    }));

    let client = Client::builder()
        .register_endpoint(cloud_ep)
        .register_endpoint(local_ep)
        .with_pii_policy(PiiPolicy::PinToLocalOrZdr)
        .build();

    // Fallback chain chooses first compliant endpoint when require_zdr is set
    let smart_zdr = CallContext::smart(SmartStrategy::Cheapest)
        .with_require_zdr(true)
        .with_fallback_chain(vec![
            ("cloud-tc".into(), "claude-sonnet-4-6".into()),
            ("local-tc".into(), "llama-3.1-8b".into()),
        ]);
    let resp = client
        .count_tokens(&smart_zdr, TokenCountRequest::from_text("ignored", "hello"))
        .await
        .unwrap();
    assert_eq!(resp.input_tokens, 42);
    assert_eq!(resp.meta.resolved_endpoint, "local-tc");
    assert_eq!(resp.meta.resolved_model, "llama-3.1-8b");

    // PII with PinToLocalOrZdr rejects non-ZDR pinned cloud endpoint
    let err = client
        .count_tokens(
            &CallContext::pinned("cloud-tc", "claude-sonnet-4-6"),
            TokenCountRequest::from_chat(ChatRequest::new(
                "claude-sonnet-4-6",
                vec![Message::user("email me at bob@example.com")],
            )),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::ContentFiltered { .. }));
}
