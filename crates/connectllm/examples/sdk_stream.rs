//! Streaming chat example accumulating text, reasoning, tool calls, and token usage.
//!
//! Run with:
//! ```sh
//! OPENAI_API_KEY=sk-... cargo run -p connectllm --example sdk_stream
//! ```

use connectllm::prelude::*;
use futures_util::StreamExt;
use std::io::Write as _;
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
            .with_openai_chat("primary", "https://api.openai.com/v1", signer)?
            .build()
    } else {
        let ollama_url =
            std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
        Client::builder()
            .with_ollama("primary", ollama_url)?
            .build()
    };

    let ctx = CallContext::pinned("primary", &model).with_cancel(CancellationToken::new());
    let req = ChatRequest::new(&model, vec![Message::user("Write a haiku about latency.")])
        .with_max_output_tokens(96);

    let mut stream = client.chat_stream(&ctx, req).await?;
    let mut acc = StreamAccumulator::new();

    while let Some(ev) = stream.next().await {
        let ev = ev?;
        if let StreamEvent::TextDelta { ref text, .. } = ev {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        acc.push(&ev);
    }
    println!();

    let final_resp = acc.finish();
    eprintln!(
        "finish_reason={:?} input_tokens={} output_tokens={}",
        final_resp.finish_reason, final_resp.usage.input_tokens, final_resp.usage.output_tokens
    );
    Ok(())
}
