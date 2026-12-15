//! Interactive LM Studio demo exercising all 3 LM Studio server APIs from one Client:
//!
//! 1. **LM Studio Native API** (`GET /api/v1/models`, `POST /api/v1/chat` sync & streaming)
//! 2. **OpenAI-Compatible API** (`POST /v1/chat/completions` sync & streaming, `POST /v1/responses`)
//! 3. **Anthropic-Compatible API** (`POST /v1/messages` sync & streaming)
//!
//! Run against a local LM Studio server with:
//! ```sh
//! cargo run -p connectllm --example lmstudio_demo
//! ```
//! Optional environment overrides:
//! - `LMSTUDIO_URL` (defaults to `http://localhost:1234`)
//! - `LMSTUDIO_MODEL` (defaults to the first loaded model, or `qwen3.5-0.8b-weight-space-programming`)

use connectllm::prelude::*;
use futures_util::StreamExt;
use std::io::Write as _;

fn rhyme_request(model: &str) -> ChatRequest {
    ChatRequest::new(model, vec![Message::user("What is your favorite color?")])
        .with_system("You answer only in rhymes.")
        .with_max_output_tokens(128)
        .with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(ReasoningEffort::None);
            reasoning
        })
}

fn print_response_summary(label: &str, resp: &ChatResponse) {
    println!("--- {label} ---");
    println!("Response : {}", resp.text().trim());
    println!(
        "Metadata : protocol={} model={} response_id={:?} in={} out={} latency_ms={}",
        resp.meta.resolved_protocol,
        resp.meta.resolved_model,
        resp.meta.provider_response_id,
        resp.usage.input_tokens,
        resp.usage.output_tokens,
        resp.meta.total_latency_ms
    );
    println!();
}

async fn run_stream(
    client: &Client,
    endpoint: &str,
    model: &str,
    label: &str,
) -> Result<(), LlmError> {
    println!("--- {label} ---");
    print!("Stream   : ");
    let _ = std::io::stdout().flush();

    let ctx = CallContext::pinned(endpoint, model).with_cancel(CancellationToken::new());
    let mut stream = client.chat_stream(&ctx, rhyme_request(model)).await?;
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
    println!(
        "Metadata : protocol={} model={} response_id={:?} finish={:?} in={} out={} latency_ms={}",
        final_resp.meta.resolved_protocol,
        final_resp.meta.resolved_model,
        final_resp.meta.provider_response_id,
        final_resp.finish_reason,
        final_resp.usage.input_tokens,
        final_resp.usage.output_tokens,
        final_resp.meta.total_latency_ms
    );
    println!();
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base_url = std::env::var("LMSTUDIO_URL")
        .unwrap_or_else(|_| "http://localhost:1234".to_string())
        .trim_end_matches('/')
        .to_string();
    let v1_url = format!("{base_url}/v1");

    let client = Client::builder()
        .with_lmstudio("lmstudio-native", &base_url)?
        .with_provider(
            "lmstudio-openai",
            Provider::openai_compatible(&v1_url),
            "lm-studio",
        )?
        .with_provider(
            "lmstudio-responses",
            Provider::OPENAI.at(&v1_url),
            "lm-studio",
        )?
        .with_provider(
            "lmstudio-anthropic",
            Provider::ANTHROPIC.at(&base_url),
            "lm-studio",
        )?
        .build();

    println!("=== LM Studio Demo ({base_url}) ===");
    let discovery_ctx = CallContext::pinned("lmstudio-native", "");
    let models = client
        .list_local_models(&discovery_ctx, "lmstudio-native")
        .await?;

    println!("Discovered {} local model(s):", models.len());
    for m in &models {
        if m.loaded {
            println!(
                "  * {} [LOADED] ctx={:?} quant={:?}",
                m.id, m.active_context_window, m.quantization
            );
        }
    }

    let model = std::env::var("LMSTUDIO_MODEL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| models.iter().find(|m| m.loaded).map(|m| m.id.clone()))
        .unwrap_or_else(|| "qwen3.5-0.8b-weight-space-programming".to_string());
    println!("\nUsing model: {model}\n");

    // 1. LM Studio Native API (/api/v1/chat)
    let native_ctx = CallContext::pinned("lmstudio-native", &model);
    let native_resp = client.chat(&native_ctx, rhyme_request(&model)).await?;
    print_response_summary("1a. LM Studio Native (/api/v1/chat)", &native_resp);
    run_stream(
        &client,
        "lmstudio-native",
        &model,
        "1b. LM Studio Native Stream (/api/v1/chat)",
    )
    .await?;

    // 2. OpenAI-Compatible API (/v1/chat/completions & /v1/responses)
    let openai_ctx = CallContext::pinned("lmstudio-openai", &model);
    let openai_resp = client.chat(&openai_ctx, rhyme_request(&model)).await?;
    print_response_summary(
        "2a. OpenAI Chat Compat (/v1/chat/completions)",
        &openai_resp,
    );
    run_stream(
        &client,
        "lmstudio-openai",
        &model,
        "2b. OpenAI Chat Compat Stream (/v1/chat/completions)",
    )
    .await?;

    let responses_ctx = CallContext::pinned("lmstudio-responses", &model);
    let responses_resp = client.chat(&responses_ctx, rhyme_request(&model)).await?;
    print_response_summary(
        "2c. OpenAI Responses Compat (/v1/responses)",
        &responses_resp,
    );

    // 3. Anthropic-Compatible API (/v1/messages)
    let anthropic_ctx = CallContext::pinned("lmstudio-anthropic", &model);
    let anthropic_resp = client.chat(&anthropic_ctx, rhyme_request(&model)).await?;
    print_response_summary("3a. Anthropic Compat (/v1/messages)", &anthropic_resp);
    run_stream(
        &client,
        "lmstudio-anthropic",
        &model,
        "3b. Anthropic Compat Stream (/v1/messages)",
    )
    .await?;

    // 4. Multi-Turn Tool Calling (/v1/responses)
    let mut weather_tool = ToolDefinition::new(
        "get_current_weather",
        r#"{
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
        }"#
        .parse()?,
    );
    weather_tool.description = Some("Get the current weather in a given location".into());
    let tool_turn1 = client
        .chat(
            &responses_ctx,
            ChatRequest::new(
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
            }),
        )
        .await?;
    println!("--- 4a. Tool Call Turn 1 (/v1/responses) ---");
    for (id, name, args) in tool_turn1.tool_uses() {
        println!("ToolUse  : id={id} name={name} args={args}");
    }
    if let Some((call_id, _, _)) = tool_turn1.tool_uses().first().copied() {
        let tool_output = r#"{"location":"Boston, MA","temperature":62,"unit":"fahrenheit","conditions":"partly cloudy"}"#;
        let tool_turn2 = client
            .chat(
                &responses_ctx,
                ChatRequest::new(
                    &model,
                    vec![
                        Message::user("What is the weather like in Boston today?"),
                        tool_turn1.message.clone(),
                        Message::tool_result(call_id, tool_output),
                    ],
                )
                .with_tools(vec![weather_tool])
                .with_tool_choice(ToolChoice::Auto)
                .with_max_output_tokens(128)
                .with_reasoning({
                    let mut reasoning = ReasoningConfig::default();
                    reasoning.effort = Some(ReasoningEffort::None);
                    reasoning
                }),
            )
            .await?;
        print_response_summary("4b. Tool Result Turn 2 (/v1/responses)", &tool_turn2);
    }

    println!("All 3 LM Studio APIs + tool calling succeeded!");
    Ok(())
}
