use crate::protocols::{LlamaCppLifecycle, VllmLifecycle};

#[test]
fn llamacpp_and_vllm_lifecycle_parsers() {
    let props = br#"{"model_alias":"qwen3-coder","default_generation_settings":{"n_ctx":65536}}"#;
    let slots = br#"[{"id":0,"is_processing":true},{"id":1,"is_processing":false},{"id":2,"is_processing":true}]"#;
    let llama = LlamaCppLifecycle::parse_props_and_slots(props, slots).unwrap();
    assert_eq!(llama[0].id, "qwen3-coder");
    assert_eq!(llama[0].active_context_window, Some(65536));
    assert_eq!(llama[0].queue_depth, Some(2));

    let vllm_models = br#"{"data":[{"id":"Qwen/Qwen3-32B","max_model_len":32768}]}"#;
    let metrics = "# HELP vllm:num_requests_running Running\nvllm:num_requests_running{model_name=\"Qwen\"} 3.0\nvllm:num_requests_waiting{model_name=\"Qwen\"} 4.0\n";
    let vllm = VllmLifecycle::parse_models_and_metrics(vllm_models, metrics).unwrap();
    assert_eq!(vllm[0].id, "Qwen/Qwen3-32B");
    assert_eq!(vllm[0].active_context_window, Some(32768));
    assert_eq!(vllm[0].queue_depth, Some(7));
}
