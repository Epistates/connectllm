//! Local by default. Explicitly opt into hosted fallback with CONNECTLLM_ALLOW_CLOUD=1.
use connectllm::engine::interceptor::BudgetGuardInterceptor;
use connectllm::prelude::*;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "llama3.2".into());
    let budget = BudgetGuardInterceptor::new(Some(100_000));
    let mut builder = Client::builder()
        .with_ollama("local", "http://127.0.0.1:11434")?
        .with_interceptor(budget.clone())
        .with_pii_policy(PiiPolicy::PinToLocalOnly);
    let mut targets = vec![("local".to_owned(), model)];
    if std::env::var("CONNECTLLM_ALLOW_CLOUD").as_deref() == Ok("1") {
        let signer = BearerAuthSigner::from_env(
            "OPENAI_API_KEY",
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )?;
        builder = builder.with_openai_responses(
            "cloud",
            "https://api.openai.com/v1",
            Arc::new(signer),
        )?;
        targets.push(("cloud".to_owned(), "gpt-5.4-mini".to_owned()));
    }
    let client = builder.try_build()?;
    let ctx = CallContext::smart(SmartStrategy::LocalFirst).with_fallback_chain(targets);
    let request = ChatRequest::new("route:local-first", vec![Message::user("What is a mutex?")])
        .with_max_output_tokens(128);
    for route in client.explain_chat(&ctx, &request).await? {
        eprintln!(
            "{} {} {:?} hold={:?} microdollars",
            route.endpoint, route.model, route.price_source, route.reservation_microdollars
        );
    }
    let result = client.chat(&ctx, request).await;
    eprintln!(
        "settled={} microdollars, reserved={}",
        budget.spent_microdollars(),
        budget.reserved_microdollars()
    );
    println!("{}", result?.text());
    Ok(())
}
