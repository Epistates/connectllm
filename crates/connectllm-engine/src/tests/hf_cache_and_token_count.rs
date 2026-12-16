use super::common::TempDirGuard;
use super::dummy_transport;
use crate::auth::NoAuthSigner;
use crate::catalog::Catalog;
use crate::hf_cache::{
    HfCache, hf_repo_dir_name, hf_repo_id_from_dir_name, infer_gguf_quantization,
    parse_hf_config_json, read_hf_config, resolve_hf_hub_cache_dir_with,
};
use crate::protocols::{
    AnthropicAdapter, GeminiAdapter, LlamaCppLifecycle, VertexAdapter, VllmLifecycle,
};
use connectllm_core::{
    CallContext, ChatRequest, ContentBlock, LocalModelInstance, Message, Role, SmartStrategy,
    TokenCountRequest, ToolDefinition, TrustedHostPolicy,
};
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

#[test]
fn hf_cache_env_precedence_unix_and_windows() {
    let make_getter = |pairs: &[(&str, &str)]| {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |k: &str| map.get(k).cloned()
    };

    // 1. HF_HUB_CACHE wins over everything
    let g1 = make_getter(&[
        ("HF_HUB_CACHE", "/custom/hf/hub"),
        ("HF_HOME", "/other/hf_home"),
        ("XDG_CACHE_HOME", "/other/xdg"),
        ("HOME", "/home/alice"),
    ]);
    assert_eq!(
        resolve_hf_hub_cache_dir_with(g1, false),
        Some(PathBuf::from("/custom/hf/hub"))
    );

    // 2. Empty/whitespace HF_HUB_CACHE falls through to HF_HOME/hub
    let g2 = make_getter(&[
        ("HF_HUB_CACHE", "   "),
        ("HF_HOME", "/data/hf_home"),
        ("XDG_CACHE_HOME", "/other/xdg"),
        ("HOME", "/home/alice"),
    ]);
    assert_eq!(
        resolve_hf_hub_cache_dir_with(g2, false),
        Some(PathBuf::from("/data/hf_home").join("hub"))
    );

    // 3. XDG_CACHE_HOME/huggingface/hub beats HOME default
    let g3 = make_getter(&[
        ("HF_HOME", ""),
        ("XDG_CACHE_HOME", "/var/cache/alice"),
        ("HOME", "/home/alice"),
    ]);
    assert_eq!(
        resolve_hf_hub_cache_dir_with(g3, false),
        Some(
            PathBuf::from("/var/cache/alice")
                .join("huggingface")
                .join("hub")
        )
    );

    // 4. Unix HOME fallback ~/.cache/huggingface/hub
    let g4 = make_getter(&[("HOME", "/home/alice")]);
    assert_eq!(
        resolve_hf_hub_cache_dir_with(g4, false),
        Some(
            PathBuf::from("/home/alice")
                .join(".cache")
                .join("huggingface")
                .join("hub")
        )
    );

    // 5. Windows %USERPROFILE%\.cache\huggingface\hub
    let g5 = make_getter(&[("USERPROFILE", r"C:\Users\alice")]);
    assert_eq!(
        resolve_hf_hub_cache_dir_with(g5, true),
        Some(
            PathBuf::from(r"C:\Users\alice")
                .join(".cache")
                .join("huggingface")
                .join("hub")
        )
    );

    // 6. Missing all env vars returns None
    let g6 = make_getter(&[]);
    assert_eq!(resolve_hf_hub_cache_dir_with(g6, false), None);
}

#[test]
fn hf_repo_normalization_and_gguf_quant_inference() {
    assert_eq!(
        hf_repo_dir_name("meta-llama/Llama-3.1-8B-Instruct").as_deref(),
        Some("models--meta-llama--Llama-3.1-8B-Instruct")
    );
    assert_eq!(
        hf_repo_dir_name("hf://Qwen/Qwen2.5-7B-Instruct").as_deref(),
        Some("models--Qwen--Qwen2.5-7B-Instruct")
    );
    assert_eq!(
        hf_repo_dir_name("https://huggingface.co/google/gemma-2-9b-it/").as_deref(),
        Some("models--google--gemma-2-9b-it")
    );
    assert_eq!(hf_repo_dir_name("gpt2").as_deref(), Some("models--gpt2"));
    assert_eq!(hf_repo_dir_name("../etc/passwd"), None);
    assert_eq!(hf_repo_dir_name("org/repo/extra"), None);
    assert_eq!(hf_repo_dir_name("org/a--b"), None);

    assert_eq!(
        hf_repo_id_from_dir_name("models--meta-llama--Llama-3.1-8B-Instruct").as_deref(),
        Some("meta-llama/Llama-3.1-8B-Instruct")
    );
    assert_eq!(
        hf_repo_id_from_dir_name("models--gpt2").as_deref(),
        Some("gpt2")
    );
    assert_eq!(hf_repo_id_from_dir_name("datasets--foo--bar"), None);

    assert_eq!(
        infer_gguf_quantization("Llama-3.1-8B-Instruct-Q4_K_M.gguf").as_deref(),
        Some("Q4_K_M")
    );
    assert_eq!(
        infer_gguf_quantization("Qwen2.5-Coder-7B-Instruct.q8_0.gguf").as_deref(),
        Some("Q8_0")
    );
    assert_eq!(
        infer_gguf_quantization("sub/model-IQ2_XXS.gguf").as_deref(),
        Some("IQ2_XXS")
    );
    assert_eq!(
        infer_gguf_quantization("model-bf16.gguf").as_deref(),
        Some("BF16")
    );
    assert_eq!(infer_gguf_quantization("plain-weights.gguf"), None);
}

#[test]
fn hf_config_json_parsing_handles_standard_vlm_and_sentinels() {
    let llama_cfg = br#"{
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "max_position_embeddings": 131072,
        "vocab_size": 128256,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "torch_dtype": "bfloat16"
    }"#;
    let parsed = parse_hf_config_json(llama_cfg).unwrap();
    assert_eq!(parsed.model_type.as_deref(), Some("llama"));
    assert_eq!(parsed.architectures, vec!["LlamaForCausalLM"]);
    assert_eq!(parsed.max_position_embeddings, Some(131_072));
    assert_eq!(parsed.context_window, Some(131_072));
    assert_eq!(parsed.num_key_value_heads, Some(8));
    assert_eq!(parsed.torch_dtype.as_deref(), Some("bfloat16"));

    // Multimodal VLM config with nested text_config
    let vlm_cfg = br#"{
        "model_type": "qwen2_5_vl",
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "text_config": {
            "max_position_embeddings": 32768,
            "hidden_size": 3584,
            "num_hidden_layers": 28
        }
    }"#;
    let vlm = parse_hf_config_json(vlm_cfg).unwrap();
    assert_eq!(vlm.max_position_embeddings, Some(32_768));
    assert_eq!(vlm.context_window, Some(32_768));
    assert_eq!(vlm.hidden_size, Some(3_584));

    // GPT-2 style n_positions + sentinel model_max_length ignored if > 100M
    let gpt2_cfg = br#"{
        "model_type": "gpt2",
        "n_positions": 1024,
        "n_embd": 768,
        "n_layer": 12,
        "n_head": 12
    }"#;
    let gpt2 = parse_hf_config_json(gpt2_cfg).unwrap();
    assert_eq!(gpt2.max_position_embeddings, None);
    assert_eq!(gpt2.context_window, Some(1024));
    assert_eq!(gpt2.hidden_size, Some(768));

    let sentinel_cfg = br#"{
        "max_position_embeddings": 1000000000000000000,
        "model_max_length": 4096
    }"#;
    let sentinel = parse_hf_config_json(sentinel_cfg).unwrap();
    assert_eq!(sentinel.max_position_embeddings, None);
    assert_eq!(sentinel.context_window, Some(4096));
}

#[test]
fn hf_cache_discovers_models_ggufs_tokenizers_enriches_and_overlays_catalog() {
    let tmp = TempDirGuard::new("hf_cache");
    let hub = tmp.path();

    // 1. Standard HF snapshot repo with refs/main + custom branch + config.json + tokenizer.json
    let llama_repo = hub.join("models--meta-llama--Llama-3.1-8B-Instruct");
    let main_rev = "1111111111111111111111111111111111111111";
    let dev_rev = "2222222222222222222222222222222222222222";
    std::fs::create_dir_all(llama_repo.join("refs")).unwrap();
    std::fs::write(llama_repo.join("refs/main"), format!("{main_rev}\n")).unwrap();
    std::fs::write(llama_repo.join("refs/dev"), dev_rev).unwrap();

    let main_snap = llama_repo.join("snapshots").join(main_rev);
    let dev_snap = llama_repo.join("snapshots").join(dev_rev);
    std::fs::create_dir_all(&main_snap).unwrap();
    std::fs::create_dir_all(&dev_snap).unwrap();

    std::fs::write(
        main_snap.join("config.json"),
        r#"{"model_type":"llama","max_position_embeddings":131072,"vocab_size":128256}"#,
    )
    .unwrap();
    std::fs::write(main_snap.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    std::fs::write(
        main_snap.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"PreTrainedTokenizerFast"}"#,
    )
    .unwrap();
    std::fs::write(
        dev_snap.join("config.json"),
        r#"{"model_type":"llama","max_position_embeddings":65536}"#,
    )
    .unwrap();

    // 2. GGUF repo without refs/main (uses newest snapshot fallback) + nested GGUF + symlinked blob on unix
    let gguf_repo = hub.join("models--bartowski--Qwen2.5-7B-Instruct-GGUF");
    let gguf_rev = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let gguf_snap = gguf_repo.join("snapshots").join(gguf_rev);
    let blobs_dir = gguf_repo.join("blobs");
    std::fs::create_dir_all(gguf_snap.join("nested")).unwrap();
    std::fs::create_dir_all(&blobs_dir).unwrap();
    std::fs::write(
        gguf_snap.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
        b"GGUF_MOCK_Q4",
    )
    .unwrap();
    std::fs::write(
        gguf_snap.join("nested/Qwen2.5-7B-Instruct-Q8_0.gguf"),
        b"GGUF_MOCK_Q8_DATA",
    )
    .unwrap();
    std::fs::write(
        gguf_snap.join("config.json"),
        r#"{"model_type":"qwen2","max_position_embeddings":32768}"#,
    )
    .unwrap();

    #[cfg(unix)]
    {
        let blob_path = blobs_dir.join("sha256_tok");
        std::fs::write(&blob_path, r#"{"version":"1.0","from":"blob"}"#).unwrap();
        std::os::unix::fs::symlink("../../blobs/sha256_tok", gguf_snap.join("tokenizer.json"))
            .unwrap();
    }

    // 3. Unsafe ref pointing to ../../etc should be ignored safely
    let bad_repo = hub.join("models--evil--UnsafeRef");
    std::fs::create_dir_all(bad_repo.join("refs")).unwrap();
    std::fs::create_dir_all(bad_repo.join("snapshots")).unwrap();
    std::fs::write(bad_repo.join("refs/main"), "../../etc").unwrap();

    let cache = HfCache::new(hub);

    // Resolve default (main) snapshot, config, tokenizer
    let tok_path = cache
        .resolve_tokenizer("meta-llama/Llama-3.1-8B-Instruct", None)
        .unwrap();
    assert_eq!(tok_path, main_snap.join("tokenizer.json"));
    assert_eq!(
        cache.resolve_context_window("meta-llama/Llama-3.1-8B-Instruct", None),
        Some(131_072)
    );
    assert_eq!(
        cache.resolve_context_window("meta-llama/Llama-3.1-8B-Instruct", Some("dev")),
        Some(65_536)
    );
    assert_eq!(
        read_hf_config(&main_snap).unwrap().max_position_embeddings,
        Some(131_072)
    );

    // Path traversal blocked
    assert_eq!(
        cache.resolve_file("meta-llama/Llama-3.1-8B-Instruct", "../secret", None),
        None
    );
    assert_eq!(cache.resolve_model("evil/UnsafeRef", None), None);

    // Tag-stripped + case-insensitive lookup for GGUF repo
    let gguf_resolved = cache
        .resolve_model("hf.co/bartowski/qwen2.5-7b-instruct-gguf:Q4_K_M", None)
        .unwrap();
    assert_eq!(gguf_resolved.repo_id, "bartowski/Qwen2.5-7B-Instruct-GGUF");
    assert_eq!(gguf_resolved.revision, gguf_rev);
    assert_eq!(gguf_resolved.gguf_files.len(), 2);
    assert_eq!(
        gguf_resolved.gguf_files[0].filename,
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    );
    assert_eq!(
        gguf_resolved.gguf_files[0].quantization.as_deref(),
        Some("Q4_K_M")
    );
    assert_eq!(
        gguf_resolved.gguf_files[1].filename,
        "nested/Qwen2.5-7B-Instruct-Q8_0.gguf"
    );
    assert_eq!(
        gguf_resolved.gguf_files[1].quantization.as_deref(),
        Some("Q8_0")
    );
    #[cfg(unix)]
    assert!(
        cache
            .resolve_tokenizer("bartowski/Qwen2.5-7B-Instruct-GGUF", None)
            .is_some()
    );

    // Discovery
    let models = cache.discover_models().unwrap();
    assert_eq!(models.len(), 3); // 2 snapshots for llama + 1 for qwen GGUF
    let ggufs = cache.discover_ggufs().unwrap();
    assert_eq!(ggufs.len(), 2);

    // LocalModelInstance enrichment fallback for unloaded models
    let mut instances = vec![
        {
            let mut instance = LocalModelInstance::default();
            instance.id = "meta-llama/Llama-3.1-8B-Instruct".into();
            instance
        },
        {
            let mut instance = LocalModelInstance::default();
            instance.id = "bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M".into();
            instance.loaded = true;
            instance.active_context_window = Some(16_384);
            instance.vram_used_bytes = Some(4_000_000_000);
            instance.queue_depth = Some(0);
            instance
        },
    ];
    cache.enrich_local_instances(&mut instances);
    assert_eq!(instances[0].active_context_window, Some(131_072));
    assert_eq!(instances[1].active_context_window, Some(16_384));
    assert_eq!(instances[1].quantization.as_deref(), Some("Q4_K_M"));

    // Catalog overlay
    let mut catalog = Catalog::builtin();
    let original_claude_ctx = catalog
        .resolve("claude-sonnet-4-6")
        .unwrap()
        .capabilities
        .context_window;
    catalog.overlay_hf_models(&models);
    let cached_entry = catalog
        .resolve("meta-llama/Llama-3.1-8B-Instruct")
        .expect("HF cached model overlaid into catalog");
    assert!(cached_entry.capabilities.local);
    assert_eq!(cached_entry.capabilities.context_window, 131_072);
    assert_eq!(
        catalog
            .resolve("claude-sonnet-4-6")
            .unwrap()
            .capabilities
            .context_window,
        original_claude_ctx
    );
}

#[test]
fn provider_count_tokens_request_and_response_conformance() {
    let transport = dummy_transport();
    let signer = Arc::new(NoAuthSigner::with_policy(
        TrustedHostPolicy::localhost_only(),
    ));
    let ctx = CallContext::smart(SmartStrategy::LocalFirst);

    // 1. Anthropic /v1/messages/count_tokens strips generation-only knobs
    let ant = AnthropicAdapter::new(
        "ant",
        "http://127.0.0.1:9999",
        transport.clone(),
        signer.clone(),
    );
    let chat = ChatRequest::new("claude-sonnet-4-6", vec![Message::user("hello world")])
        .with_system("Be brief.")
        .with_max_output_tokens(2048)
        .with_temperature(0.4)
        .with_top_p(0.9)
        .with_stop_sequences(vec!["STOP".into()]);
    let (ant_body, _) = ant
        .build_count_tokens_body(&ctx, &TokenCountRequest::from_chat(chat.clone()))
        .unwrap();
    assert_eq!(ant_body["model"], "claude-sonnet-4-6");
    assert!(ant_body.get("max_tokens").is_none());
    assert!(ant_body.get("temperature").is_none());
    assert!(ant_body.get("top_p").is_none());
    assert!(ant_body.get("stop_sequences").is_none());
    assert!(ant_body.get("stream").is_none());
    assert_eq!(ant_body["system"][0]["text"], "Be brief.");

    let ant_resp = ant
        .parse_count_tokens_response(
            "claude-sonnet-4-6",
            br#"{"input_tokens":42,"cache_read_input_tokens":10}"#,
            Some("req_ant_1".into()),
            5,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(ant_resp.input_tokens, 42);
    assert_eq!(ant_resp.cached_input_tokens, Some(10));
    assert_eq!(ant_resp.meta.resolved_protocol, "anthropic_messages");

    // 2. Gemini :countTokens (simple contents vs generateContentRequest wrapper)
    let gem = GeminiAdapter::new(
        "gem",
        "http://127.0.0.1:9999",
        transport.clone(),
        signer.clone(),
    );
    let (simple_gem, _) = gem
        .build_count_tokens_body(
            &ctx,
            &TokenCountRequest::from_text("gemini-2.5-flash", "hi"),
        )
        .unwrap();
    assert!(simple_gem.get("contents").is_some());
    assert!(simple_gem.get("generateContentRequest").is_none());

    let tool_chat = ChatRequest::new("gemini-2.5-flash", vec![Message::user("weather?")])
        .with_system("sys")
        .with_tools(vec![{
            let mut tool = ToolDefinition::new(
                "get_weather",
                json!({"type":"object","properties":{"city":{"type":"string"}}}),
            );
            tool.description = Some("Get weather".into());
            tool
        }]);
    let (wrapped_gem, _) = gem
        .build_count_tokens_body(&ctx, &TokenCountRequest::from_chat(tool_chat.clone()))
        .unwrap();
    assert_eq!(
        wrapped_gem["generateContentRequest"]["model"],
        "models/gemini-2.5-flash"
    );
    assert!(wrapped_gem["generateContentRequest"]["tools"].is_array());

    let gem_resp = gem
        .parse_count_tokens_response(
            "gemini-2.5-flash",
            br#"{"totalTokens":99,"cachedContentTokenCount":24}"#,
            None,
            4,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(gem_resp.input_tokens, 99);
    assert_eq!(gem_resp.cached_input_tokens, Some(24));
    assert_eq!(gem_resp.meta.resolved_protocol, "gemini_generate");

    // 3. Vertex AI :countTokens sends top-level payload (no generateContentRequest wrapper)
    let vertex = VertexAdapter::new(
        "vtx",
        "proj",
        "us-central1",
        transport.clone(),
        signer.clone(),
    );
    let (vtx_body, _) = vertex
        .gemini()
        .build_count_tokens_body(&ctx, &TokenCountRequest::from_chat(tool_chat))
        .unwrap();
    assert!(vtx_body.get("generateContentRequest").is_none());
    assert!(vtx_body.get("contents").is_some());
    assert!(vtx_body.get("tools").is_some());
    let vtx_resp = vertex
        .gemini()
        .parse_count_tokens_response(
            "gemini-2.5-flash",
            br#"{"totalTokens":88}"#,
            None,
            3,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(vtx_resp.input_tokens, 88);
    assert_eq!(vtx_resp.meta.resolved_protocol, "vertex_generate");

    // 4. llama.cpp /tokenize
    let llama = LlamaCppLifecycle::new(
        "llama",
        "http://127.0.0.1:9999",
        transport.clone(),
        signer.clone(),
    );
    let l_req =
        TokenCountRequest::from_text("local-gguf", "hello rust").with_add_special_tokens(true);
    let l_body = llama.build_tokenize_request_body(&l_req).unwrap();
    assert_eq!(
        l_body,
        json!({"content": "hello rust", "add_special": true})
    );

    let l_chat_body = llama
        .build_tokenize_request_body(&TokenCountRequest::from_chat(ChatRequest::new(
            "local-gguf",
            vec![Message::user("hi"), Message::assistant("hey")],
        )))
        .unwrap();
    assert_eq!(l_chat_body["content"], "hi\nhey");

    let l_resp_ints = llama
        .parse_tokenize_response("local-gguf", br#"{"tokens":[1,2,3,4]}"#, None, 2)
        .unwrap();
    assert_eq!(l_resp_ints.input_tokens, 4);
    assert_eq!(l_resp_ints.tokens, Some(vec![1, 2, 3, 4]));
    assert_eq!(l_resp_ints.meta.resolved_protocol, "llamacpp_native");

    let l_resp_objs = llama
        .parse_tokenize_response(
            "local-gguf",
            br#"{"tokens":[{"id":10,"piece":"hi"},{"id":20,"piece":"!"}]}"#,
            None,
            2,
        )
        .unwrap();
    assert_eq!(l_resp_objs.input_tokens, 2);
    assert_eq!(l_resp_objs.tokens, Some(vec![10, 20]));

    // 5. vLLM /tokenize (prompt vs messages+tools, count + max_model_len)
    let vllm = VllmLifecycle::new("vllm", "http://127.0.0.1:9999", transport, signer);
    let v_text_body = vllm
        .build_tokenize_request_body(
            &TokenCountRequest::from_text("Qwen/Qwen2.5-7B-Instruct", "hello")
                .with_add_special_tokens(false),
        )
        .unwrap();
    assert_eq!(
        v_text_body,
        json!({
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "prompt": "hello",
            "add_special_tokens": false
        })
    );

    let v_chat = ChatRequest::new(
        "Qwen/Qwen2.5-7B-Instruct",
        vec![
            Message::system("sys"),
            Message::user("call tool"),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id: "c1".into(),
                    name: "fn_a".into(),
                    input: json!({"x":1}),
                    provider_item_id: None,
                    extra: Default::default(),
                }],
            ),
            Message::tool_result("c1", "ok"),
        ],
    )
    .with_tools(vec![{
        let mut tool = ToolDefinition::new("fn_a", json!({"type":"object"}));
        tool.description = Some("desc".into());
        tool
    }]);
    let v_chat_body = vllm
        .build_tokenize_request_body(&TokenCountRequest::from_chat(v_chat))
        .unwrap();
    assert_eq!(v_chat_body["add_generation_prompt"], true);
    assert_eq!(v_chat_body["messages"].as_array().unwrap().len(), 4);
    assert_eq!(v_chat_body["tools"][0]["function"]["name"], "fn_a");

    let v_resp = vllm
        .parse_tokenize_response(
            "Qwen/Qwen2.5-7B-Instruct",
            br#"{"count":17,"max_model_len":32768,"tokens":[101,102,103]}"#,
            None,
            1,
        )
        .unwrap();
    assert_eq!(v_resp.input_tokens, 17);
    assert_eq!(v_resp.max_context_window, Some(32_768));
    assert_eq!(v_resp.tokens, Some(vec![101, 102, 103]));
    assert_eq!(v_resp.meta.resolved_protocol, "vllm_native");
}

#[test]
fn hf_cache_reads_the_legacy_hub_cache_variable_after_hf_hub_cache() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| (*v).to_string())
        }
    };
    assert_eq!(
        resolve_hf_hub_cache_dir_with(
            env(&[
                ("HUGGINGFACE_HUB_CACHE", "/legacy/hub"),
                ("HF_HOME", "/hf_home"),
                ("HOME", "/home/alice"),
            ]),
            false
        ),
        Some(PathBuf::from("/legacy/hub"))
    );
    assert_eq!(
        resolve_hf_hub_cache_dir_with(
            env(&[
                ("HF_HUB_CACHE", "/new/hub"),
                ("HUGGINGFACE_HUB_CACHE", "/legacy/hub"),
            ]),
            false
        ),
        Some(PathBuf::from("/new/hub"))
    );
}

#[cfg(unix)]
#[test]
fn hf_cache_ignores_snapshot_links_that_leave_the_repository_blobs() {
    use std::os::unix::fs::symlink;
    let tmp = TempDirGuard::new("hf_links");
    let hub = tmp.path().join("hub");
    let repo = hub.join("models--org--Model-GGUF");
    let rev = "cccccccccccccccccccccccccccccccccccccccc";
    let snap = repo.join("snapshots").join(rev);
    std::fs::create_dir_all(&snap).unwrap();
    std::fs::create_dir_all(repo.join("blobs")).unwrap();
    // Files outside the repository that planted links point at.
    let outside = tmp.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(
        outside.join("config.json"),
        r#"{"model_type":"evil","max_position_embeddings":999}"#,
    )
    .unwrap();
    std::fs::write(outside.join("secret.gguf"), b"GGUF").unwrap();
    std::fs::write(outside.join("tokenizer.json"), b"{}").unwrap();
    symlink(outside.join("config.json"), snap.join("config.json")).unwrap();
    symlink(outside.join("secret.gguf"), snap.join("model-Q4_K_M.gguf")).unwrap();
    symlink(
        "../../../../outside/tokenizer.json",
        snap.join("tokenizer.json"),
    )
    .unwrap();
    // A link into the repository's own blobs is how the hub stores files.
    std::fs::write(repo.join("blobs").join("sha_q8"), b"GGUF8").unwrap();
    symlink("../../blobs/sha_q8", snap.join("model-Q8_0.gguf")).unwrap();

    let cache = HfCache::new(&hub);
    let model = cache.resolve_model("org/Model-GGUF", None).unwrap();
    assert_eq!(model.config_path, None);
    assert_eq!(model.config, None);
    assert_eq!(model.tokenizer_path, None);
    let names: Vec<_> = model
        .gguf_files
        .iter()
        .map(|g| g.filename.as_str())
        .collect();
    assert_eq!(names, ["model-Q8_0.gguf"]);
    assert_eq!(cache.resolve_config("org/Model-GGUF", None), None);
    assert_eq!(cache.resolve_tokenizer("org/Model-GGUF", None), None);
    assert!(
        cache
            .resolve_file("org/Model-GGUF", "model-Q8_0.gguf", None)
            .is_some()
    );
    assert_eq!(
        cache.resolve_file("org/Model-GGUF", "model-Q4_K_M.gguf", None),
        None
    );
}
