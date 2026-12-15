//! Basic non-streaming chat example using OpenAI Responses or a local runtime.
//!
//! Run with:
//! ```sh
//! OPENAI_API_KEY=sk-... cargo run -p connectllm --example sdk_chat
//! ```

use connectllm::prelude::*;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = std::env::var("CONNECTLLM_MODEL").unwrap_or_else(|_| "gpt-5.4-mini".to_string());

    let client = if std::env::var("OPENAI_API_KEY").is_ok() {
        let signer = Arc::new(BearerAuthSigner::from_env(
            "OPENAI_API_KEY",
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )?);
        Client::builder()
            .with_openai_responses("primary", "https://api.openai.com/v1", signer)?
            .build()
    } else {
        let ollama_url =
            std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
        Client::builder()
            .with_ollama("primary", ollama_url)?
            .build()
    };

    let ctx = CallContext::pinned("primary", &model).with_cancel(CancellationToken::new());
    let req = ChatRequest::new(
        &model,
        vec![Message::user(
            "Give two concise benefits of Rust type safety.",
        )],
    )
    .with_system("Respond concisely in bullet points.")
    .with_max_output_tokens(128);

    let resp = client.chat(&ctx, req).await?;
    println!("{}", resp.text());
    eprintln!(
        "endpoint={} model={} input_tokens={} output_tokens={} latency_ms={}",
        resp.meta.resolved_endpoint,
        resp.meta.resolved_model,
        resp.usage.input_tokens,
        resp.usage.output_tokens,
        resp.meta.total_latency_ms
    );
    Ok(())
}
