use super::common::{MockResp, spawn_mock_server};
use crate::Client;
use crate::Provider;
use crate::auth::NoAuthSigner;
use crate::protocols::OpenResponsesAdapter;
use crate::transport::{HttpTransport, TransportConfig};
use connectllm_core::{
    CallContext, ChatRequest, Message, ResponseFormat, TokenCountInput, TokenCountRequest,
};
use serde_json::{Value, json};
use std::sync::Arc;

#[tokio::test]
async fn openai_responses_token_count_strips_generation_fields_and_parses_response() {
    let (url, captured) = spawn_mock_server(|req| {
        assert_eq!(req.method, "POST");
        assert_eq!(req.target, "/v1/responses/input_tokens");
        MockResp::json(
            200,
            json!({
                "object": "response.input_tokens",
                "input_tokens": 42
            }),
        )
    });

    let client = Client::builder()
        .with_provider(
            "openai",
            Provider::OPENAI.at(format!("{url}/v1")),
            "sk-test",
        )
        .unwrap()
        .build();
    let ctx = CallContext::pinned("openai", "gpt-5.4-mini");

    let mut chat_req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("Count me")])
        .with_system("Be brief")
        .with_max_output_tokens(256);
    chat_req.temperature = Some(0.5);
    chat_req.top_p = Some(0.9);
    chat_req.response_format = Some(ResponseFormat::JsonObject);

    let tc_resp = client
        .count_tokens(&ctx, TokenCountRequest::from_chat(chat_req))
        .await
        .unwrap();
    assert_eq!(tc_resp.input_tokens, 42);
    assert_eq!(tc_resp.meta.resolved_protocol, "open_responses");

    let text_tc = client
        .count_tokens(&ctx, TokenCountRequest::from_text("gpt-5.4-mini", "hello"))
        .await
        .unwrap();
    assert_eq!(text_tc.input_tokens, 42);

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let chat_body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(chat_body["model"], "gpt-5.4-mini");
    assert_eq!(chat_body["instructions"], "Be brief");
    assert!(chat_body.get("stream").is_none());
    assert!(chat_body.get("max_output_tokens").is_none());
    assert!(chat_body.get("temperature").is_none());
    assert!(chat_body.get("top_p").is_none());
    assert!(chat_body.get("text").is_none());

    // Direct adapter build_input_tokens_body sanity check
    let transport = HttpTransport::new(TransportConfig::default()).unwrap();
    let adapter = OpenResponsesAdapter::new(
        "openai",
        format!("{url}/v1"),
        transport,
        Arc::new(NoAuthSigner::localhost()),
    );
    let (raw_body, _) = adapter
        .build_input_tokens_body(&ctx, &TokenCountRequest::from_text("m", "hi"))
        .unwrap();
    assert_eq!(raw_body["input"], "hi");
    let _ = TokenCountInput::Text { text: "ok".into() };
}
