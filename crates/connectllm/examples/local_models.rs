//! Local runtime model & VRAM/queue discovery example (Ollama / LM Studio / llama.cpp).
//!
//! Run with:
//! ```sh
//! OLLAMA_URL=http://127.0.0.1:11434 cargo run -p connectllm --example local_models
//! ```

use connectllm::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base_url =
        std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());

    let client = Client::builder().with_ollama("ollama", &base_url)?.build();

    let ctx = CallContext::pinned("ollama", "");
    let models = client.list_local_models(&ctx, "ollama").await?;

    if models.is_empty() {
        println!("No models reported at {base_url}");
    } else {
        for m in models {
            println!(
                "id={:<24} loaded={:<5} ctx={:?} vram_bytes={:?} quant={:?}",
                m.id, m.loaded, m.active_context_window, m.vram_used_bytes, m.quantization
            );
        }
    }
    Ok(())
}
