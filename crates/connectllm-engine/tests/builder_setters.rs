//! The config types a host builds by hand are `#[non_exhaustive]`, so from another crate they
//! are built with `new` or `Default` and the `with_*` setters.

use connectllm_core::{
    CacheControl, CacheTtl, CapabilityLevel, DiscoveredModel, FallbackModel, LocalModelInstance,
    ModelCapabilities, ModelDiscoveryOptions, ReasoningConfig, ReasoningEffort, RerankRequest,
    ToolDefinition,
};
use connectllm_engine::catalog::CatalogModelEntry;
use connectllm_engine::interceptor::RetryPolicy;
use connectllm_engine::transport::TransportConfig;
use serde_json::json;
use std::time::Duration;

#[test]
fn reasoning_cache_and_local_instance_are_built_with_setters() {
    let reasoning = ReasoningConfig::default()
        .with_effort(ReasoningEffort::High)
        .with_budget_tokens(2_048)
        .with_include_thoughts(true);
    assert_eq!(reasoning.effort, Some(ReasoningEffort::High));
    assert_eq!(reasoning.budget_tokens, Some(2_048));
    assert_eq!(reasoning.include_thoughts, Some(true));

    let cache = CacheControl::default()
        .with_ttl(CacheTtl::Ephemeral1h)
        .with_key("k");
    assert_eq!(cache.ttl, CacheTtl::Ephemeral1h);
    assert_eq!(cache.key.as_deref(), Some("k"));

    let inst = LocalModelInstance::new("qwen3:8b")
        .with_loaded(true)
        .with_quantization("Q4_K_M")
        .with_active_context_window(16_384)
        .with_vram_used_bytes(5_000_000_000)
        .with_queue_depth(2);
    assert_eq!(inst.id, "qwen3:8b");
    assert!(inst.loaded);
    assert_eq!(inst.quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(inst.active_context_window, Some(16_384));
    assert_eq!(inst.vram_used_bytes, Some(5_000_000_000));
    assert_eq!(inst.queue_depth, Some(2));
}

#[test]
fn the_other_hand_built_config_types_have_setters() {
    let model = DiscoveredModel::new("m")
        .with_display_name("M")
        .with_context_window(8_192)
        .with_supports_chat(true)
        .with_supports_tools(true);
    assert_eq!(model.id, "m");
    assert_eq!(model.context_window, Some(8_192));
    assert!(model.supports_chat && !model.supports_embeddings);

    let fallback = FallbackModel::new("f")
        .with_max_output_tokens(100)
        .with_speed("fast")
        .with_reasoning(ReasoningConfig::default().with_effort(ReasoningEffort::Low));
    assert_eq!(fallback.speed.as_deref(), Some("fast"));

    let rerank = RerankRequest::new("r", "q", vec!["a".into()]).with_top_n(1);
    assert_eq!(rerank.top_n, Some(1));

    let tool = ToolDefinition::new("t", json!({"type": "object"}))
        .with_strict(true)
        .with_cache_control(CacheControl::ephemeral_5m());
    assert!(tool.strict && tool.cache_control.is_some());

    let opts = ModelDiscoveryOptions::default()
        .with_chat_only(true)
        .with_vertex_publishers(["google"]);
    assert!(opts.chat_only);
    assert_eq!(opts.vertex_publishers, vec!["google".to_string()]);

    let caps = ModelCapabilities::default()
        .with_context_window(100_000)
        .with_max_output_tokens(8_000)
        .with_tools(CapabilityLevel::Native)
        .with_local(true);
    let entry = CatalogModelEntry::new("m", "acme", caps)
        .with_aliases(["m-latest"])
        .with_zdr(true)
        .with_source_url("https://example.com");
    assert_eq!(entry.aliases, vec!["m-latest".to_string()]);
    assert_eq!(entry.capabilities.context_window, 100_000);
    assert!(entry.zdr && !entry.deprecated);

    let retry = RetryPolicy::default()
        .with_max_attempts(5)
        .with_base_backoff(Duration::from_millis(10))
        .with_jitter(false);
    assert_eq!((retry.max_attempts, retry.jitter), (5, false));

    let transport = TransportConfig::default()
        .with_max_response_bytes(1_024)
        .with_default_header("x-team", "a");
    assert_eq!(transport.max_response_bytes, 1_024);
    assert_eq!(
        transport.default_headers,
        vec![("x-team".into(), "a".into())]
    );
}
