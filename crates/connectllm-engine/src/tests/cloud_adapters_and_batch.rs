use super::dummy_transport;
use crate::Client;
use crate::Provider;
use crate::auth::BearerAuthSigner;
use crate::batch::{
    build_anthropic_batch_submit_body, build_multipart_batch_upload, encode_openai_batch_jsonl,
    parse_anthropic_batch_job, parse_anthropic_batch_result_line, parse_openai_batch_job,
    parse_openai_batch_result_line, preflight_batch_submit,
};
use crate::cloud_auth::{AwsCredentials, AwsSigV4Signer, StaticAwsCredentials};
use crate::protocols::{
    AnthropicAdapter, BedrockConverseAdapter, OpenAiChatAdapter, VertexAdapter,
};
use connectllm_core::{
    BatchInput, BatchItem, BatchModel, BatchState, BatchSubmitRequest, CacheControl, CallContext,
    ChatRequest, ContentBlock, DegradationPolicy, ErrorDisposition, FinishReason, LlmError,
    Message, OpaqueToken, ReasoningBlock, ResponseFormat, Role, SecretString, SmartStrategy,
    TrustedHostPolicy,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn bedrock_converse_and_batch_roundtrip() {
    let creds = AwsCredentials {
        access_key_id: "AKIA".into(),
        secret_access_key: SecretString::from("SECRET"),
        session_token: None,
    };
    let signer = Arc::new(AwsSigV4Signer::bedrock(
        "us-east-1",
        Arc::new(StaticAwsCredentials(creds)),
    ));
    let adapter = BedrockConverseAdapter::new("bedrock", "us-east-1", dummy_transport(), signer)
        .with_role_arn("arn:aws:iam::123:role/BedrockBatch");

    let req = ChatRequest::new(
        "anthropic.claude-sonnet-4-6-v1:0",
        vec![
            Message::system("Rubric").with_cache_control(CacheControl::ephemeral_5m()),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::Reasoning({
                    let mut block = ReasoningBlock::default();
                    block.text = Some("Thought".into());
                    block.signature = Some(OpaqueToken::new("bedrock", "sig_b1"));
                    block
                })],
            ),
            Message::user("Evaluate"),
        ],
    )
    .with_response_format(ResponseFormat::JsonSchema {
        name: "Grade".into(),
        description: Some("Grade output".into()),
        schema: json!({"type":"object","properties":{"score":{"type":"integer"}}}),
        strict: true,
    });

    // Claude 4.x emits native Converse `outputConfig.textFormat`
    let native_ctx = CallContext::pinned("bedrock", "anthropic.claude-sonnet-4-6-v1:0");
    let (native_body, native_emulated, _) = adapter.build_converse_body(&native_ctx, &req).unwrap();
    assert_eq!(native_emulated, None);
    assert_eq!(
        native_body["outputConfig"]["textFormat"]["type"],
        "json_schema"
    );
    assert_eq!(native_body["system"][1]["cachePoint"]["type"], "default");
    assert_eq!(
        native_body["messages"][0]["content"][0]["reasoningContent"]["reasoningText"]["signature"],
        "sig_b1"
    );

    // Emulated models use forced tool use under DegradationPolicy::Emulate
    let emu_adapter =
        adapter
            .clone()
            .with_model_capabilities("anthropic.claude-3-5-sonnet-20241022-v2:0", {
                let mut caps = connectllm_core::ModelCapabilities::default();
                caps.json_schema = connectllm_core::CapabilityLevel::Emulated;
                caps
            });
    let mut emu_req = req.clone();
    emu_req.model = "anthropic.claude-3-5-sonnet-20241022-v2:0".into();
    let ctx = CallContext::pinned("bedrock", "anthropic.claude-3-5-sonnet-20241022-v2:0")
        .with_degradation(DegradationPolicy::Emulate);
    let (body, emulated, _) = emu_adapter.build_converse_body(&ctx, &emu_req).unwrap();
    assert_eq!(emulated.as_deref(), Some("Grade"));
    assert_eq!(body["system"][1]["cachePoint"]["type"], "default");
    assert_eq!(
        body["messages"][0]["content"][0]["reasoningContent"]["reasoningText"]["signature"],
        "sig_b1"
    );

    let resp_json = br#"{
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": "tu_1", "name": "Grade", "input": {"score": 5}}}
                ]
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 25, "outputTokens": 10, "cacheReadInputTokens": 15}
    }"#;
    let parsed = adapter
        .parse_converse_response(
            "anthropic.claude-sonnet-4-6-v1:0",
            resp_json,
            None,
            20,
            emulated.as_deref(),
            Vec::new(),
        )
        .unwrap();
    assert_eq!(parsed.finish_reason, FinishReason::Stop);
    assert_eq!(parsed.usage.cached_input_tokens, Some(15));
    let v: serde_json::Value = parsed.parse_json().unwrap();
    assert_eq!(v["score"], 5);

    // Bedrock Batch JSONL & job status/output parsing
    let line = BedrockConverseAdapter::build_batch_jsonl_line("row-1", body);
    assert!(line.contains("\"recordId\":\"row-1\""));
    let job_json = br#"{
        "jobArn": "arn:aws:bedrock:us-east-1:123:model-invocation-job/abc",
        "status": "Completed",
        "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://bucket/out/"}}
    }"#;
    let job = adapter.parse_batch_job_response(job_json).unwrap();
    assert_eq!(job.state, BatchState::Completed);
    assert_eq!(job.output_uri.as_deref(), Some("s3://bucket/out/"));

    let ok_line = r#"{"recordId":"r1","modelOutput":{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn","usage":{"inputTokens":2,"outputTokens":1}}}"#;
    let outcome = adapter.parse_batch_output_line("claude", ok_line);
    assert_eq!(outcome.custom_id, "r1");
    assert_eq!(outcome.result.unwrap().text(), "ok");

    let err_line = r#"{"recordId":"r2","error":{"errorCode":"ValidationException","errorMessage":"too long"}}"#;
    let err_out = adapter.parse_batch_output_line("claude", err_line);
    assert!(err_out.result.is_err());
    assert_eq!(
        err_out.error_disposition,
        Some(ErrorDisposition::DeadLetterRow)
    );
}

#[test]
fn vertex_chat_and_batch_parsing() {
    let signer = Arc::new(BearerAuthSigner::new(
        "ya29.tok",
        TrustedHostPolicy::https_hosts(["us-central1-aiplatform.googleapis.com"]),
    ));
    let adapter = VertexAdapter::new(
        "vertex",
        "my-proj",
        "us-central1",
        dummy_transport(),
        signer,
    );

    let job_body =
        adapter.build_create_job_body("gemini-2.5-pro", "gs://b/in.jsonl", "gs://b/out/", "idem-1");
    assert_eq!(job_body["model"], "publishers/google/models/gemini-2.5-pro");
    assert_eq!(
        job_body["inputConfig"]["gcsSource"]["uris"][0],
        "gs://b/in.jsonl"
    );

    let job = adapter
        .parse_batch_job_response(
            br#"{"name":"projects/p/locations/us-central1/batchPredictionJobs/1","state":"JOB_STATE_SUCCEEDED","outputInfo":{"gcsOutputDirectory":"gs://b/out/run1"}}"#,
        )
        .unwrap();
    assert_eq!(job.state, BatchState::Completed);
    assert_eq!(job.output_uri.as_deref(), Some("gs://b/out/run1"));

    let out_line = r#"{"custom_id":"v1","response":{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"vertex-ok"}]}}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}}"#;
    let row = adapter.parse_batch_output_line("gemini-2.5-pro", out_line);
    assert_eq!(row.custom_id, "v1");
    assert_eq!(row.result.unwrap().text(), "vertex-ok");
}

#[test]
fn anthropic_and_openai_batch_builders_and_zdr_preflight() {
    let ant = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "ant-key",
            TrustedHostPolicy::https_hosts(["api.anthropic.com"]),
        )),
    );
    let oai = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "oai-key",
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )),
    );

    let items = vec![BatchItem {
        custom_id: "row-1".into(),
        request: ChatRequest::new("claude-sonnet-4-6", vec![Message::user("Hello")]),
    }];
    let mut req = BatchSubmitRequest::new(
        "claude-sonnet-4-6",
        BatchInput::Inline {
            items: items.clone(),
        },
        "idem-zdr",
    );
    req.completion_window_hours = Some(24);

    // Smart routing with require_zdr = true MUST reject non-ZDR first-party batch.
    let zdr_ctx = CallContext::smart(SmartStrategy::Cheapest).with_require_zdr(true);
    let ant_caps = ant.batch_capabilities("claude-sonnet-4-6");
    let err = preflight_batch_submit(&zdr_ctx, &ant_caps, "anthropic", &req).unwrap_err();
    assert!(matches!(err, LlmError::UnsupportedCapability { .. }));

    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let sub_body: serde_json::Value =
        serde_json::from_slice(&build_anthropic_batch_submit_body(&ant, &ctx, &items).unwrap())
            .unwrap();
    assert_eq!(sub_body["requests"][0]["custom_id"], "row-1");

    let ant_job = parse_anthropic_batch_job(
        "anthropic",
        br#"{"id":"msgbatch_1","processing_status":"ended","request_counts":{"processing":0,"succeeded":2,"errored":1,"canceled":0,"expired":0},"results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"}"#,
    )
    .unwrap();
    assert_eq!(ant_job.state, BatchState::Completed);
    assert_eq!(ant_job.completed, 2);
    assert_eq!(ant_job.failed, 1);

    let ant_err_line = r#"{"custom_id":"r2","result":{"type":"errored","error":{"type":"invalid_request_error","message":"bad"}}}"#;
    let r2 = parse_anthropic_batch_result_line(&ant, ant_err_line);
    assert_eq!(r2.error_disposition, Some(ErrorDisposition::DeadLetterRow));

    // OpenAI Batch JSONL + Multipart + result parsing
    let jsonl = encode_openai_batch_jsonl(&oai, &ctx, &items).unwrap();
    let jsonl_str = std::str::from_utf8(&jsonl).unwrap();
    assert!(jsonl_str.contains("\"/v1/chat/completions\""));
    let mp = build_multipart_batch_upload::<()>("b123", "in.jsonl", jsonl.len(), |buf| {
        buf.extend_from_slice(&jsonl);
        Ok(())
    })
    .unwrap();
    let mp_str = String::from_utf8_lossy(&mp);
    assert!(mp_str.contains("name=\"purpose\"\r\n\r\nbatch"));
    assert!(mp_str.contains("filename=\"in.jsonl\""));

    let oai_job = parse_openai_batch_job(
        "openai",
        br#"{"id":"batch_1","status":"completed","request_counts":{"total":2,"completed":2,"failed":0},"output_file_id":"file-out-1"}"#,
    )
    .unwrap();
    assert_eq!(oai_job.state, BatchState::Completed);
    assert_eq!(oai_job.output_uri.as_deref(), Some("file-out-1"));

    let oai_line = r#"{"custom_id":"row-1","response":{"status_code":200,"request_id":"req_1","body":{"id":"c1","model":"gpt-5.4-mini","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"done"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}}}"#;
    let oai_out = parse_openai_batch_result_line(&oai, oai_line);
    assert_eq!(oai_out.result.unwrap().text(), "done");
}

#[test]
fn bedrock_binary_eventstream_crc32_decode_reasoning_tools_usage_and_merging() {
    use crate::protocols::bedrock::{
        BedrockConverseStreamDecoder, crc32_ieee, encode_event_stream_message,
    };
    use crate::transport::percent_encode_path_segment;
    use connectllm_core::{
        MediaKind, MediaSource, ReasoningConfig, ReasoningEffort, StreamAccumulator,
    };

    // 1. Standard IEEE CRC32 check value
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    // 2. Percent-encoding of inference-profile ARN model IDs
    let arn = "arn:aws:bedrock:us-east-1:123456:inference-profile/us.anthropic.claude:0";
    let enc = percent_encode_path_segment(arn);
    assert!(!enc.contains('/'));
    assert!(!enc.contains(':'));

    // 3. Consecutive Tool result merging + Document block + ReasoningConfig
    let creds = AwsCredentials {
        access_key_id: "AKIA".into(),
        secret_access_key: SecretString::from("SECRET"),
        session_token: None,
    };
    let signer = Arc::new(AwsSigV4Signer::bedrock(
        "us-east-1",
        Arc::new(StaticAwsCredentials(creds)),
    ));
    let adapter = BedrockConverseAdapter::new("bedrock", "us-east-1", dummy_transport(), signer);
    let req = ChatRequest::new(
        arn,
        vec![
            Message::new(
                Role::User,
                vec![ContentBlock::Media {
                    extra: Default::default(),
                    kind: MediaKind::Document,
                    source: MediaSource::Bytes {
                        mime_type: "application/pdf".into(),
                        data: bytes::Bytes::from_static(b"%PDF"),
                    },
                    detail: None,
                    cache_control: None,
                }],
            ),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::ToolUse {
                        id: "t1".into(),
                        name: "fn1".into(),
                        input: json!({}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                    ContentBlock::ToolUse {
                        id: "t2".into(),
                        name: "fn2".into(),
                        input: json!({}),
                        provider_item_id: None,
                        extra: Default::default(),
                    },
                ],
            ),
            Message::tool_result("t1", "res1"),
            Message::tool_result("t2", "res2"),
        ],
    )
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::Medium);
        reasoning.include_thoughts = Some(true);
        reasoning
    });
    let ctx = CallContext::pinned("bedrock", arn);
    let (body, _, _) = adapter.build_converse_body(&ctx, &req).unwrap();
    assert_eq!(body["messages"].as_array().unwrap().len(), 3);
    assert_eq!(
        body["messages"][0]["content"][0]["document"]["format"],
        "pdf"
    );
    assert_eq!(body["messages"][2]["content"].as_array().unwrap().len(), 2);
    assert_eq!(
        body["additionalModelRequestFields"]["thinking"]["budget_tokens"],
        8192
    );

    // 4. Native binary EventStream ConverseStream decoding over arbitrary chunk splits
    let mut wire = Vec::new();
    wire.extend_from_slice(&encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", "messageStart")],
        br#"{"role":"assistant"}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[
            (":message-type", "event"),
            (":event-type", "contentBlockDelta"),
        ],
        br#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"deliberating"}}}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[
            (":message-type", "event"),
            (":event-type", "contentBlockDelta"),
        ],
        br#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"sig_bd_1"}}}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[
            (":message-type", "event"),
            (":event-type", "contentBlockDelta"),
        ],
        br#"{"contentBlockIndex":1,"delta":{"text":"Final answer"}}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[
            (":message-type", "event"),
            (":event-type", "contentBlockStart"),
        ],
        br#"{"contentBlockIndex":2,"start":{"toolUse":{"toolUseId":"call_b1","name":"lookup"}}}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[
            (":message-type", "event"),
            (":event-type", "contentBlockDelta"),
        ],
        br#"{"contentBlockIndex":2,"delta":{"toolUse":{"input":"{\"q\":\"abc\"}"}}}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[
            (":message-type", "event"),
            (":event-type", "contentBlockStop"),
        ],
        br#"{"contentBlockIndex":2}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", "messageStop")],
        br#"{"stopReason":"tool_use"}"#,
    ));
    wire.extend_from_slice(&encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", "metadata")],
        br#"{"usage":{"inputTokens":10,"outputTokens":4,"cacheReadInputTokens":5,"cacheWriteInputTokens":2}}"#,
    ));

    let mut dec = BedrockConverseStreamDecoder::new(
        "bedrock".into(),
        arn.into(),
        Some("req_bd".into()),
        Vec::new(),
    );
    let mut acc = StreamAccumulator::new();
    for chunk in wire.chunks(9) {
        for ev in dec.push_bytes(chunk) {
            acc.push(&ev.unwrap());
        }
    }
    for ev in dec.finish() {
        acc.push(&ev.unwrap());
    }
    let resp = acc.finish();
    assert_eq!(resp.reasoning_text().as_deref(), Some("deliberating"));
    assert_eq!(
        resp.reasoning_blocks()[0]
            .signature
            .as_ref()
            .map(|s| s.value.as_str()),
        Some("sig_bd_1")
    );
    assert_eq!(resp.text(), "Final answer");
    assert_eq!(resp.tool_uses()[0].1, "lookup");
    assert_eq!(resp.tool_uses()[0].2["q"], "abc");
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    // Total Input Semantics: 10 uncached + 5 cache_read + 2 cache_write = 17
    assert_eq!(resp.usage.input_tokens, 17);
}

#[test]
fn rerank_adapter_azure_openai_and_provider_presets_work() {
    use crate::auth::HeaderAuthSigner;
    use crate::protocols::HttpRerankAdapter;
    use connectllm_core::RerankRequest;

    let rerank = HttpRerankAdapter::new(
        "cohere",
        "https://api.cohere.com/v2",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "k",
            TrustedHostPolicy::https_hosts(["api.cohere.com"]),
        )),
    )
    .with_rerank_path("/rerank");

    let mut req = RerankRequest::new("rerank-v3.5", "q", vec!["d1".into(), "d2".into()]);
    req.top_n = Some(1);
    let body = rerank.build_request_body(&req);
    assert_eq!(body["top_n"], 1);
    assert_eq!(body["documents"].as_array().unwrap().len(), 2);

    // Cohere format
    let cohere_parsed = rerank
        .parse_response(
            "rerank-v3.5",
            br#"{"results":[{"index":1,"relevance_score":0.94}],"meta":{"billed_units":{"input_tokens":18}}}"#,
            Some("req_c".into()),
            12,
        )
        .unwrap();
    assert_eq!(cohere_parsed.results[0].index, 1);
    assert_eq!(cohere_parsed.usage.input_tokens, 18);

    // Voyage format (`data`)
    let voyage_parsed = rerank
        .parse_response(
            "rerank-2",
            br#"{"data":[{"index":0,"relevance_score":0.88}],"usage":{"total_tokens":25}}"#,
            None,
            5,
        )
        .unwrap();
    assert_eq!(voyage_parsed.results[0].index, 0);
    assert_eq!(voyage_parsed.usage.input_tokens, 25);

    // TEI format (top-level array with `score`)
    let tei_parsed = rerank
        .parse_response("bge-reranker", br#"[{"index":0,"score":0.77}]"#, None, 3)
        .unwrap();
    assert_eq!(tei_parsed.results.len(), 1);
    assert!((tei_parsed.results[0].relevance_score - 0.77).abs() < 1e-4);

    // ClientBuilder presets & Azure OpenAI registration
    let azure_signer = Arc::new(
        HeaderAuthSigner::new(
            "api-key",
            "az-secret",
            TrustedHostPolicy::https_hosts(["myres.openai.azure.com"]),
        )
        .unwrap(),
    );
    let client = Client::builder()
        .with_azure_openai(
            "azure",
            "https://myres.openai.azure.com",
            "gpt-4o-prod",
            "2024-10-21",
            azure_signer,
        )
        .unwrap()
        .with_rerank(
            "cohere",
            "https://api.cohere.com/v2",
            None,
            Arc::new(BearerAuthSigner::new(
                "ck",
                TrustedHostPolicy::https_hosts(["api.cohere.com"]),
            )),
        )
        .unwrap()
        .with_provider("groq", Provider::GROQ, "gk")
        .unwrap()
        .with_provider("deepseek", Provider::DEEPSEEK, "dk")
        .unwrap()
        .with_provider("together", Provider::TOGETHER, "tk")
        .unwrap()
        .with_provider("fireworks", Provider::FIREWORKS, "fk")
        .unwrap()
        .with_provider("xai", Provider::XAI, "xk")
        .unwrap()
        .build();

    assert!(client.endpoints()["azure"].chat.is_some());
    assert!(client.endpoints()["azure"].embeddings.is_some());
    assert!(client.endpoints()["cohere"].rerank.is_some());
    assert!(client.endpoints()["groq"].chat.is_some());
    assert!(client.endpoints()["deepseek"].chat.is_some());
    assert!(client.endpoints()["together"].chat.is_some());
    assert!(client.endpoints()["fireworks"].chat.is_some());
    assert!(client.endpoints()["xai"].chat.is_some());

    // Custom-base-URL & API-key one-line presets + Vertex models/ normalization
    let compat = Client::builder()
        .with_provider(
            "ant-custom",
            Provider::ANTHROPIC.at("http://127.0.0.1:4001"),
            "ant-k",
        )
        .unwrap()
        .with_provider("ant-official", Provider::ANTHROPIC, "ant-k2")
        .unwrap()
        .with_provider(
            "gem-custom",
            Provider::GEMINI.at("https://proxy.example.com:8443/v1beta"),
            "gem-k",
        )
        .unwrap()
        .with_provider("gem-official", Provider::GEMINI, "gem-k2")
        .unwrap()
        .with_provider(
            "or-custom",
            Provider::OPENAI.at("http://localhost:8080/v1"),
            "or-k",
        )
        .unwrap()
        .with_provider("or-official", Provider::OPENAI, "or-k2")
        .unwrap()
        .with_azure_openai_api_key(
            "az-key",
            "https://myres.openai.azure.com",
            "gpt-4o",
            "2024-10-21",
            "az-k",
        )
        .unwrap()
        .build();
    assert!(compat.endpoints()["ant-custom"].chat.is_some());
    assert!(compat.endpoints()["ant-official"].chat.is_some());
    assert!(compat.endpoints()["gem-custom"].chat.is_some());
    assert!(compat.endpoints()["gem-official"].embeddings.is_some());
    assert!(compat.endpoints()["or-custom"].chat.is_some());
    assert!(compat.endpoints()["or-official"].chat.is_some());
    assert!(compat.endpoints()["az-key"].chat.is_some());

    let vertex = VertexAdapter::new(
        "vertex",
        "proj",
        "us-central1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "tok",
            TrustedHostPolicy::https_hosts(["us-central1-aiplatform.googleapis.com"]),
        )),
    );
    let job_body = vertex.build_create_job_body(
        "models/gemini-2.5-pro",
        "gs://in/a.jsonl",
        "gs://out/",
        "idem",
    );
    assert_eq!(job_body["model"], "publishers/google/models/gemini-2.5-pro");
}

#[test]
fn vertex_predict_embeddings_and_bedrock_cache_and_reasoning_conformance() {
    use connectllm_core::{
        CacheControl, EmbeddingRequest, EmbeddingTask, LlmError, ReasoningConfig, ReasoningEffort,
        ToolChoice, ToolDefinition,
    };

    // 1. Vertex :predict embeddings builder & parser
    let vertex = VertexAdapter::new(
        "vertex",
        "proj",
        "us-central1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "tok",
            TrustedHostPolicy::https_hosts(["us-central1-aiplatform.googleapis.com"]),
        )),
    );
    let mut emb_req = EmbeddingRequest::new(
        "models/text-embedding-005",
        vec!["hello vertex".into(), "second text".into()],
    );
    emb_req.task = EmbeddingTask::RetrievalQuery;
    emb_req.dimensions = Some(256);
    let (path, body) = vertex.build_embed_requests(&emb_req).unwrap().remove(0);
    assert_eq!(
        path,
        "/v1/projects/proj/locations/us-central1/publishers/google/models/text-embedding-005:predict"
    );
    assert_eq!(body["instances"][0]["content"], "hello vertex");
    assert_eq!(body["instances"][0]["task_type"], "RETRIEVAL_QUERY");
    assert_eq!(body["parameters"]["outputDimensionality"], 256);

    let pred_resp = br#"{
        "predictions": [
            {"embeddings": {"values": [0.25, 0.5], "statistics": {"token_count": 3}}},
            {"embeddings": {"values": [0.75, 1.0], "statistics": {"token_count": 5}}}
        ]
    }"#;
    let parsed_emb = vertex
        .parse_embed_response("text-embedding-005", pred_resp, Some("vx-1".into()), 12)
        .unwrap();
    assert_eq!(parsed_emb.dimensions, 2);
    assert_eq!(parsed_emb.embeddings[0], vec![0.25, 0.5]);
    assert_eq!(parsed_emb.embeddings[1], vec![0.75, 1.0]);
    assert_eq!(parsed_emb.usage.input_tokens, 8);
    assert_eq!(parsed_emb.meta.provider_request_id.as_deref(), Some("vx-1"));

    // 2. Bedrock 1h cachePoint TTL + toolConfig cachePoint + Amazon Nova reasoning + Claude guards
    let bedrock = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "tok",
            TrustedHostPolicy::https_hosts(["bedrock-runtime.us-east-1.amazonaws.com"]),
        )),
    );

    let mut nova_req = ChatRequest::new(
        "amazon.nova-pro-v1:0",
        vec![
            Message::system("Sys prompt").with_cache_control(CacheControl::ephemeral_1h()),
            Message::user("Reason via Nova"),
        ],
    )
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.effort = Some(ReasoningEffort::High);
        reasoning
    });
    nova_req.tools = vec![{
        let mut tool = ToolDefinition::new("get_info", json!({"type": "object"}));
        tool.description = Some("Get info".into());
        tool.cache_control = Some(CacheControl::ephemeral_1h());
        tool
    }];
    let nova_ctx = CallContext::pinned("bedrock", "amazon.nova-pro-v1:0");
    let (nova_body, _, _) = bedrock.build_converse_body(&nova_ctx, &nova_req).unwrap();
    assert_eq!(
        nova_body["system"][1]["cachePoint"],
        json!({"type": "default", "ttl": "1h"})
    );
    assert_eq!(
        nova_body["toolConfig"]["tools"][1]["cachePoint"],
        json!({"type": "default", "ttl": "1h"})
    );
    assert_eq!(
        nova_body["additionalModelRequestFields"]["reasoningConfig"],
        json!({"type": "enabled", "maxReasoningEffort": "high"})
    );
    assert!(
        nova_body["additionalModelRequestFields"]
            .get("thinking")
            .is_none()
    );

    let mut claude_req = ChatRequest::new(
        "us.anthropic.claude-sonnet-4-6-v1:0",
        vec![Message::user("Think via Bedrock")],
    )
    .with_reasoning({
        let mut reasoning = ReasoningConfig::default();
        reasoning.budget_tokens = Some(500);
        reasoning.include_thoughts = Some(true);
        reasoning
    });
    claude_req.temperature = Some(0.4);
    claude_req.top_p = Some(0.9);
    claude_req.max_output_tokens = Some(1024);
    let claude_ctx = CallContext::pinned("bedrock", "us.anthropic.claude-sonnet-4-6-v1:0");
    let (claude_body, _, claude_warnings) = bedrock
        .build_converse_body(&claude_ctx, &claude_req)
        .unwrap();
    assert_eq!(
        claude_body["additionalModelRequestFields"]["thinking"]["budget_tokens"],
        1024
    );
    assert!(
        claude_body["inferenceConfig"]["maxTokens"]
            .as_u64()
            .unwrap()
            > 1024
    );
    assert!(claude_body["inferenceConfig"].get("temperature").is_none());
    assert!(claude_body["inferenceConfig"].get("topP").is_none());
    assert!(claude_warnings.len() >= 3);

    claude_req.tools = vec![{
        let mut tool = ToolDefinition::new("lookup", json!({"type": "object"}));
        tool.description = Some("Lookup".into());
        tool
    }];
    claude_req.tool_choice = Some(ToolChoice::Required);
    let strict_bd = CallContext::pinned("bedrock", "us.anthropic.claude-sonnet-4-6-v1:0")
        .with_degradation(DegradationPolicy::Strict);
    assert!(matches!(
        bedrock.build_converse_body(&strict_bd, &claude_req),
        Err(LlmError::InvalidRequest { .. })
    ));
}

#[test]
fn bedrock_q4_2026_native_schema_strict_tools_service_tier_and_adaptive_claude() {
    use connectllm_core::{ReasoningConfig, ReasoningEffort, ToolDefinition};

    let bedrock = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "tok",
            TrustedHostPolicy::https_hosts(["bedrock-runtime.us-east-1.amazonaws.com"]),
        )),
    );

    let mut req = ChatRequest::new(
        "us.anthropic.claude-sonnet-5-5-v1:0",
        vec![Message::user("Produce a plan")],
    )
    .with_reasoning({ let mut reasoning = ReasoningConfig::default(); reasoning.effort = Some(ReasoningEffort::XHigh); reasoning.include_thoughts = Some(true); reasoning })
    .with_response_format(ResponseFormat::JsonSchema {
        name: "Plan".into(),
        description: Some("Execution plan".into()),
        schema: json!({"type": "object", "properties": {"step": {"type": "string"}}, "additionalProperties": false}),
        strict: true,
    })
    .with_service_tier("priority");
    req.tools = vec![{
        let mut tool = ToolDefinition::new(
            "run_step",
            json!({"type": "object", "properties": {"id": {"type": "string"}}}),
        );
        tool.description = Some("Execute a step".into());
        tool.strict = true;
        tool
    }];

    let ctx = CallContext::pinned("bedrock", "us.anthropic.claude-sonnet-5-5-v1:0");
    let (body, emulated, warnings) = bedrock.build_converse_body(&ctx, &req).unwrap();
    assert_eq!(emulated, None);
    assert!(warnings.is_empty());
    assert_eq!(body["serviceTier"]["type"], "priority");
    assert_eq!(body["toolConfig"]["tools"][0]["toolSpec"]["strict"], true);
    assert_eq!(body["outputConfig"]["textFormat"]["type"], "json_schema");
    assert_eq!(
        body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"],
        "Plan"
    );
    let schema_str = body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        .as_str()
        .unwrap();
    let parsed_schema: serde_json::Value = serde_json::from_str(schema_str).unwrap();
    assert_eq!(parsed_schema["additionalProperties"], false);
    assert_eq!(
        body["additionalModelRequestFields"]["thinking"]["type"],
        "adaptive"
    );
    // Effort is a native Converse field, beside the structured-output format.
    assert_eq!(body["outputConfig"]["effort"], "xhigh");
    assert!(body["additionalModelRequestFields"]["output_config"].is_null());
}

#[tokio::test]
async fn audit_gcs_prefix_returns_every_shard_or_an_error() {
    use super::common::{MockHttpServer, MockResp, TempDirGuard};
    use crate::auth::NoAuthSigner;
    use crate::cloud_auth::GcsBlobStager;
    use connectllm_core::BlobStager;
    let server = MockHttpServer::start(|r, _| {
        if r.target.contains("pageToken=second") {
            MockResp::json(200, json!({"items":[{"name":"out/b.jsonl"}]}))
        } else if r.target.contains("prefix=") {
            MockResp::json(
                200,
                json!({"items":[{"name":"out/a.jsonl"},{"name":"out/manifest.jsonl"}],"nextPageToken":"second"}),
            )
        } else if r.target.contains("a.jsonl") {
            MockResp::text(200, "application/jsonl", b"{\"id\":1}\n".to_vec())
        } else {
            MockResp::text(200, "application/jsonl", b"{\"id\":2}\n".to_vec())
        }
    });
    let stager = GcsBlobStager::with_signer(
        "bucket",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_api_base_url(&server.base_url);
    let dir = TempDirGuard::new("multi_shard");
    let dest = dir.path().join("output.jsonl");
    let ctx = CallContext::pinned("ep", "fixture");
    stager
        .download_jsonl(&ctx, "gs://bucket/out/", &dest)
        .await
        .unwrap();
    let body = std::fs::read_to_string(dest).unwrap();
    assert_eq!(body, "{\"id\":1}\n{\"id\":2}\n");
}

#[test]
fn vertex_failed_rows_keep_the_provider_error_and_never_halt() {
    let signer = Arc::new(BearerAuthSigner::new(
        "ya29.tok",
        TrustedHostPolicy::https_hosts(["us-central1-aiplatform.googleapis.com"]),
    ));
    let adapter = VertexAdapter::new("vertex", "p", "us-central1", dummy_transport(), signer);
    // The documented failure shape: `status` is the error text and `response` is empty.
    let invalid = r#"{"key":"v9","status":"Bad Request: {\"error\": {\"code\": 400, \"message\": \"Please use a valid role: user, model.\", \"status\": \"INVALID_ARGUMENT\"}}","processed_time":"2024-11-01T18:13:16.826+00:00","request":{"contents":[]},"response":{}}"#;
    let row = adapter.parse_batch_output_line("gemini-2.5-pro", invalid);
    assert_eq!(row.custom_id, "v9");
    assert!(row.result.as_ref().unwrap_err().contains("valid role"));
    assert_eq!(row.error_disposition, Some(ErrorDisposition::DeadLetterRow));

    let limited = r#"{"key":"v10","status":"Too Many Requests: {\"error\": {\"code\": 429, \"status\": \"RESOURCE_EXHAUSTED\"}}","response":{}}"#;
    let row = adapter.parse_batch_output_line("gemini-2.5-pro", limited);
    assert_eq!(
        row.error_disposition,
        Some(ErrorDisposition::RetryAfter(None))
    );
    let unavailable =
        r#"{"key":"v11","status":"UNAVAILABLE: the service is overloaded","response":{}}"#;
    let row = adapter.parse_batch_output_line("gemini-2.5-pro", unavailable);
    assert_eq!(
        row.error_disposition,
        Some(ErrorDisposition::RetryAfter(None))
    );
    // The older object form, with a google.rpc code.
    let object = r#"{"custom_id":"v12","status":{"code":8,"message":"quota"},"response":{}}"#;
    let row = adapter.parse_batch_output_line("gemini-2.5-pro", object);
    assert_eq!(row.custom_id, "v12");
    assert_eq!(
        row.error_disposition,
        Some(ErrorDisposition::RetryAfter(None))
    );
    // An empty status string is a success.
    let ok = r#"{"key":"v13","status":"","response":{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"fine"}]}}]}}"#;
    assert_eq!(
        adapter
            .parse_batch_output_line("gemini-2.5-pro", ok)
            .result
            .unwrap()
            .text(),
        "fine"
    );

    // The row ID travels in the documented top-level `key`, which Vertex echoes.
    let line = VertexAdapter::build_batch_jsonl_line("row-1", json!({"contents": []}));
    let line: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(line["key"], "row-1");
    assert!(line.get("custom_id").is_none());

    // completionStats (int64 counts arrive as strings) set the job's counts.
    let job = adapter
        .parse_batch_job_response(
            br#"{"name":"projects/p/locations/us-central1/batchPredictionJobs/1","state":"JOB_STATE_PARTIALLY_SUCCEEDED","completionStats":{"successfulCount":"7","failedCount":"2","incompleteCount":"1"}}"#,
        )
        .unwrap();
    assert_eq!((job.total, job.completed, job.failed), (10, 7, 3));
}

#[tokio::test]
async fn vertex_results_skip_incremental_copies_and_check_completion_stats() {
    use super::common::{MockHttpServer, MockResp};
    use crate::auth::NoAuthSigner;
    use crate::cloud_auth::GcsBlobStager;
    use futures_util::StreamExt;

    for (successful, expect_count_error) in [("1", false), ("2", true)] {
        let server = MockHttpServer::start(move |r, _| {
            if r.target.contains("batchPredictionJobs/1") {
                MockResp::json(
                    200,
                    json!({
                        "name": "projects/p/locations/us-central1/batchPredictionJobs/1",
                        "state": "JOB_STATE_SUCCEEDED",
                        "outputInfo": {"gcsOutputDirectory": "gs://b/out/prediction-model-1"},
                        "completionStats": {"successfulCount": successful, "failedCount": "1"},
                    }),
                )
            } else if r.target.contains("/o?prefix=") {
                assert!(
                    r.target.contains("prefix=out%2Fprediction-model-1%2F"),
                    "{}",
                    r.target
                );
                MockResp::json(
                    200,
                    json!({"items": [
                        {"name": "out/prediction-model-1/incremental_predictions/0.jsonl"},
                        {"name": "out/prediction-model-1/predictions.jsonl"},
                    ]}),
                )
            } else if r.target.contains("predictions.jsonl") {
                assert!(
                    !r.target.contains("incremental"),
                    "read an incremental copy"
                );
                MockResp::text(
                    200,
                    "application/jsonl",
                    concat!(
                        r#"{"key":"a","status":"","response":{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"A"}]}}]}}"#,
                        "\n",
                        r#"{"key":"b","status":"RESOURCE_EXHAUSTED: try later","response":{}}"#,
                        "\n"
                    ),
                )
            } else {
                MockResp::text(404, "text/plain", "unexpected")
            }
        });
        let signer = Arc::new(NoAuthSigner::localhost());
        let stager = GcsBlobStager::with_signer("b", dummy_transport(), signer.clone())
            .with_api_base_url(&server.base_url);
        let adapter = VertexAdapter::new("vertex", "p", "us-central1", dummy_transport(), signer)
            .with_base_url(&server.base_url)
            .with_blob_stager(Arc::new(stager));
        let ctx = CallContext::pinned("vertex", "gemini-2.5-pro");
        let mut rows = adapter
            .stream_batch_results(
                &ctx,
                "projects/p/locations/us-central1/batchPredictionJobs/1",
            )
            .await
            .unwrap();
        let a = rows.next().await.unwrap().unwrap();
        assert_eq!(a.result.unwrap().text(), "A");
        let b = rows.next().await.unwrap().unwrap();
        assert_eq!(
            b.error_disposition,
            Some(ErrorDisposition::RetryAfter(None))
        );
        let end = rows.next().await;
        if expect_count_error {
            assert!(end.unwrap().is_err(), "a missing row must fail the stream");
        } else {
            assert!(end.is_none());
        }
    }
}

#[tokio::test]
async fn bedrock_results_read_only_the_jobs_directory_and_check_the_manifest() {
    use super::common::{MockHttpServer, MockResp};
    use crate::auth::NoAuthSigner;
    use crate::cloud_auth::S3BlobStager;
    use futures_util::StreamExt;

    for (processed, expect_count_error) in [(2, false), (3, true)] {
        let server = MockHttpServer::start(move |r, _| {
            if r.target.starts_with("/model-invocation-job/") {
                MockResp::json(
                    200,
                    json!({
                        "jobArn": "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abc123def456",
                        "status": "Completed",
                        "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://bkt/out/"}},
                    }),
                )
            } else if r
                .target
                .ends_with("/bkt/out/abc123def456/manifest.json.out")
            {
                MockResp::json(
                    200,
                    json!({"totalRecordCount": 3, "processedRecordCount": processed,
                           "successRecordCount": 1, "errorRecordCount": processed - 1}),
                )
            } else if r.target.contains("list-type=2") {
                // Listing is scoped to this job's directory, not the shared output prefix.
                assert!(
                    r.target.contains("prefix=out%2Fabc123def456%2F"),
                    "{}",
                    r.target
                );
                MockResp::text(
                    200,
                    "application/xml",
                    b"<ListBucketResult><Contents><Key>out/abc123def456/in.jsonl.out</Key></Contents><Contents><Key>out/abc123def456/manifest.json.out</Key></Contents></ListBucketResult>".to_vec(),
                )
            } else if r.target.ends_with("/bkt/out/abc123def456/in.jsonl.out") {
                MockResp::text(
                    200,
                    "application/jsonl",
                    concat!(
                        r#"{"recordId":"r1","modelOutput":{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn","usage":{"inputTokens":2,"outputTokens":1}}}"#,
                        "\n",
                        r#"{"recordId":"r2","error":{"errorCode":429,"errorMessage":"throttled"}}"#,
                        "\n"
                    ),
                )
            } else {
                MockResp::text(404, "text/plain", format!("unexpected {}", r.target))
            }
        });
        let creds = Arc::new(StaticAwsCredentials(AwsCredentials {
            access_key_id: "AKIA".into(),
            secret_access_key: SecretString::from("SECRET"),
            session_token: None,
        }));
        let stager = S3BlobStager::new("bkt", "us-east-1", dummy_transport(), creds)
            .with_endpoint_base_url(&server.base_url);
        let adapter = BedrockConverseAdapter::new(
            "bedrock",
            "us-east-1",
            dummy_transport(),
            Arc::new(NoAuthSigner::localhost()),
        )
        .with_base_urls(&server.base_url, &server.base_url)
        .with_blob_stager(Arc::new(stager));
        let ctx = CallContext::pinned("bedrock", "anthropic.claude-sonnet-4-6-v1:0");
        let arn = "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abc123def456";
        let job = adapter.batch_status(&ctx, arn).await.unwrap();
        assert_eq!((job.total, job.completed, job.failed), (3, 1, 2));
        let mut rows = adapter.stream_batch_results(&ctx, arn).await.unwrap();
        assert_eq!(rows.next().await.unwrap().unwrap().custom_id, "r1");
        let r2 = rows.next().await.unwrap().unwrap();
        assert_eq!(
            r2.error_disposition,
            Some(ErrorDisposition::RetryAfter(None))
        );
        let end = rows.next().await;
        if expect_count_error {
            assert!(end.unwrap().is_err(), "a missing row must fail the stream");
        } else {
            assert!(end.is_none());
        }
    }
}

#[test]
fn bedrock_jobs_use_the_converse_format_and_quota_caps() {
    let creds = Arc::new(StaticAwsCredentials(AwsCredentials {
        access_key_id: "AKIA".into(),
        secret_access_key: SecretString::from("SECRET"),
        session_token: None,
    }));
    let adapter = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        Arc::new(AwsSigV4Signer::bedrock("us-east-1", creds)),
    );
    let body = BedrockConverseAdapter::build_create_job_body(
        "anthropic.claude-sonnet-4-6-v1:0",
        "s3://b/in.jsonl",
        "s3://b/out/",
        "arn:aws:iam::123:role/R",
        "key",
        None,
    );
    assert_eq!(body["modelInvocationType"], "Converse");

    let caps = adapter.batch_capabilities("m");
    assert_eq!(caps.min_items, Some(100));
    assert_eq!(caps.max_items, Some(100_000));
    assert_eq!(caps.max_bytes, Some(1_000_000_000));
    assert_eq!(
        adapter
            .clone()
            .with_batch_max_records(500)
            .batch_capabilities("m")
            .max_items,
        Some(500)
    );

    for (error, disposition) in [
        (
            r#"{"errorCode":400,"errorMessage":"bad"}"#,
            ErrorDisposition::DeadLetterRow,
        ),
        (
            r#"{"errorCode":"429","errorMessage":"slow"}"#,
            ErrorDisposition::RetryAfter(None),
        ),
        (
            r#"{"errorCode":"ThrottlingException","errorMessage":"slow"}"#,
            ErrorDisposition::RetryAfter(None),
        ),
        (
            r#"{"errorCode":503,"errorMessage":"down"}"#,
            ErrorDisposition::RetryAfter(None),
        ),
    ] {
        let line = format!(r#"{{"recordId":"r","error":{error}}}"#);
        let row = adapter.parse_batch_output_line("claude", &line);
        assert_eq!(row.error_disposition, Some(disposition), "{error}");
    }
}

#[test]
fn openai_rows_are_retried_cancelled_or_dead_lettered_by_cause() {
    let oai = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "k",
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )),
    );
    for (line, disposition) in [
        (
            r#"{"id":"batch_req_1","custom_id":"r1","response":null,"error":{"code":"batch_expired","message":"This request could not be executed before the completion window expired."}}"#,
            ErrorDisposition::RetryAfter(None),
        ),
        (
            r#"{"custom_id":"r2","response":{"status_code":429,"body":{"error":{"message":"rate limited"}}}}"#,
            ErrorDisposition::RetryAfter(None),
        ),
        (
            r#"{"custom_id":"r3","response":{"status_code":500,"body":{"error":{"message":"oops"}}}}"#,
            ErrorDisposition::RetryAfter(None),
        ),
        (
            r#"{"custom_id":"r4","response":null,"error":{"code":"batch_cancelled","message":"cancelled"}}"#,
            ErrorDisposition::Cancelled,
        ),
        (
            r#"{"custom_id":"r5","response":{"status_code":400,"body":{"error":{"message":"bad","type":"invalid_request_error"}}}}"#,
            ErrorDisposition::DeadLetterRow,
        ),
    ] {
        let row = parse_openai_batch_result_line(&oai, line);
        assert_eq!(row.error_disposition, Some(disposition), "{line}");
        assert!(row.result.is_err());
    }
}

#[tokio::test]
async fn openai_batches_validate_the_window_and_support_responses_lines() {
    use crate::batch::encode_openai_batch_jsonl;
    use crate::protocols::OpenResponsesAdapter;

    let signer = Arc::new(BearerAuthSigner::new(
        "k",
        TrustedHostPolicy::https_hosts(["api.openai.com"]),
    ));
    let oai = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        signer.clone(),
    );
    let ctx = CallContext::pinned("openai", "gpt-5.4-mini");
    let items = vec![BatchItem {
        custom_id: "row-1".into(),
        request: ChatRequest::new("gpt-5.4-mini", vec![Message::user("Hello")]),
    }];
    let mut req = BatchSubmitRequest::new(
        "gpt-5.4-mini",
        BatchInput::Inline {
            items: items.clone(),
        },
        "idem-window",
    );
    req.completion_window_hours = Some(48);
    let err = oai.submit_batch(&ctx, req).await.unwrap_err();
    assert!(
        matches!(&err, LlmError::InvalidRequest { message, .. } if message.contains("24h")),
        "{err:?}"
    );

    let responses = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        signer,
    );
    let jsonl = encode_openai_batch_jsonl(&responses, &ctx, &items).unwrap();
    let line: serde_json::Value =
        serde_json::from_slice(jsonl.strip_suffix(b"\n").unwrap()).unwrap();
    assert_eq!(line["url"], "/v1/responses");
    assert_eq!(line["custom_id"], "row-1");
    assert!(line["body"].get("input").is_some(), "{line}");
    assert!(line["body"].get("messages").is_none(), "{line}");

    let out = r#"{"custom_id":"row-1","response":{"status_code":200,"request_id":"req_1","body":{"id":"resp_1","object":"response","status":"completed","model":"gpt-5.4-mini","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":3,"output_tokens":1}}}}"#;
    let row = parse_openai_batch_result_line(&responses, out);
    assert_eq!(row.result.unwrap().text(), "hi");
}

#[tokio::test]
async fn gemini_inline_results_need_keys_and_the_request_count() {
    use super::common::{MockHttpServer, MockResp};
    use crate::auth::NoAuthSigner;
    use crate::protocols::GeminiAdapter;
    use futures_util::StreamExt;

    let ok = json!({"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"x"}]}}]});
    for (responses, count, last_is_error) in [
        // A row without its echoed key cannot be matched to a request.
        (
            json!([{"metadata":{"key":"a"},"response":ok}, {"response":ok}]),
            "2",
            true,
        ),
        (
            json!([{"metadata":{"key":"a"},"response":ok}, {"metadata":{"key":"a"},"response":ok}]),
            "2",
            true,
        ),
        // Fewer rows than requests.
        (json!([{"metadata":{"key":"a"},"response":ok}]), "2", true),
        (
            json!([{"metadata":{"key":"a"},"response":ok}, {"metadata":{"key":"b"},"error":{"code":8,"message":"quota"}}]),
            "2",
            false,
        ),
    ] {
        let body = json!({
            "name": "batches/1",
            "state": "BATCH_STATE_SUCCEEDED",
            "batchStats": {"requestCount": count},
            "dest": {"inlinedResponses": {"inlinedResponses": responses}},
        });
        let server = MockHttpServer::start(move |_, _| MockResp::json(200, body.clone()));
        let adapter = GeminiAdapter::new(
            "gemini",
            &server.base_url,
            dummy_transport(),
            Arc::new(NoAuthSigner::localhost()),
        );
        let ctx = CallContext::pinned("gemini", "gemini-2.5-pro");
        let rows: Vec<_> = adapter
            .stream_batch_results(&ctx, "batches/1")
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(rows.last().unwrap().is_err(), last_is_error, "{rows:?}");
        if !last_is_error {
            assert_eq!(
                rows[1].as_ref().unwrap().error_disposition,
                Some(ErrorDisposition::RetryAfter(None))
            );
        }
    }
}

#[tokio::test]
async fn staged_results_yield_rows_before_later_shards_are_fetched() {
    use super::common::{MockHttpServer, MockResp};
    use crate::auth::NoAuthSigner;
    use crate::cloud_auth::GcsBlobStager;
    use futures_util::StreamExt;

    let server = MockHttpServer::start(|r, _| {
        if r.target.contains("/o?prefix=") {
            MockResp::json(
                200,
                json!({"items": [{"name": "out/a.jsonl"}, {"name": "out/b.jsonl"}]}),
            )
        } else if r.target.contains("a.jsonl") {
            MockResp::text(200, "application/jsonl", "{\"key\":\"1\"}\n")
        } else {
            MockResp::text(200, "application/jsonl", "{\"key\":\"2\"}")
        }
    });
    let stager: Arc<dyn connectllm_core::BlobStager> = Arc::new(
        GcsBlobStager::with_signer("b", dummy_transport(), Arc::new(NoAuthSigner::localhost()))
            .with_api_base_url(&server.base_url),
    );
    let ctx = CallContext::pinned("vertex", "m");
    let parse = |line: &str| {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        connectllm_core::BatchRowOutcome::failure(
            v["key"].as_str().unwrap(),
            "x",
            ErrorDisposition::DeadLetterRow,
        )
    };
    let mut rows =
        crate::batch::staged::results(&ctx, stager, "gs://b/out/", Some(2), |s| s, parse)
            .await
            .unwrap();
    assert_eq!(rows.next().await.unwrap().unwrap().custom_id, "1");
    let fetched: Vec<String> = server
        .requests
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.target.clone())
        .collect();
    assert!(
        !fetched.iter().any(|t| t.contains("b.jsonl")),
        "second shard fetched before the first row was consumed: {fetched:?}"
    );
    assert_eq!(rows.next().await.unwrap().unwrap().custom_id, "2");
    assert!(rows.next().await.is_none());
}

#[tokio::test]
async fn stagers_upload_large_files_in_parts_without_buffering_the_file() {
    use super::common::{MockHttpServer, MockResp, TempDirGuard};
    use crate::auth::NoAuthSigner;
    use crate::cloud_auth::{GcsBlobStager, S3BlobStager};
    use crate::crypto::sha256_hex;
    use connectllm_core::BlobStager;
    use std::sync::Mutex;

    let dir = TempDirGuard::new("multipart");
    let file = dir.path().join("in.jsonl");
    let content = b"{\"a\":1}\n{\"b\":2}\n{\"c\":3}\n".to_vec();
    std::fs::write(&file, &content).unwrap();
    let ctx = CallContext::pinned("ep", "m");

    for (s3, fail_part) in [(true, false), (false, false), (true, true)] {
        let parts = Arc::new(Mutex::new(Vec::<(u64, Vec<u8>)>::new()));
        let parts_srv = parts.clone();
        let server = MockHttpServer::start(move |r, _| {
            if s3 {
                // Every request signs the SHA-256 of its own body.
                assert_eq!(
                    r.headers.get("x-amz-content-sha256").map(String::as_str),
                    Some(sha256_hex(&r.body).as_str()),
                    "{}",
                    r.target
                );
                assert!(r.headers["authorization"].contains("x-amz-content-sha256"));
            }
            if r.method == "POST" && r.target.ends_with("?uploads") {
                MockResp::text(
                    200,
                    "application/xml",
                    "<InitiateMultipartUploadResult><UploadId>up/1</UploadId></InitiateMultipartUploadResult>",
                )
            } else if r.method == "PUT" && r.target.contains("partNumber=") {
                assert!(r.target.contains("uploadId=up%2F1"), "{}", r.target);
                let n: u64 = r
                    .target
                    .split("partNumber=")
                    .nth(1)
                    .unwrap()
                    .split('&')
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
                if fail_part && n == 2 {
                    return MockResp::text(500, "text/plain", "boom");
                }
                parts_srv.lock().unwrap().push((n, r.body.clone()));
                let mut resp = MockResp::text(200, "text/plain", "");
                resp.headers.push(("etag".into(), format!("\"etag{n}\"")));
                resp
            } else if r.method == "POST" && r.target.contains("?uploadId=") {
                let xml = String::from_utf8_lossy(&r.body).to_string();
                assert!(
                    xml.contains("<PartNumber>3</PartNumber><ETag>&quot;etag3&quot;</ETag>"),
                    "{xml}"
                );
                MockResp::text(200, "application/xml", "<CompleteMultipartUploadResult/>")
            } else if r.method == "DELETE" && r.target.contains("?uploadId=up%2F1") {
                parts_srv.lock().unwrap().push((0, b"aborted".to_vec()));
                MockResp::text(204, "text/plain", "")
            } else {
                MockResp::text(
                    404,
                    "text/plain",
                    format!("unexpected {} {}", r.method, r.target),
                )
            }
        });
        let stager: Box<dyn BlobStager> = if s3 {
            let creds = Arc::new(StaticAwsCredentials(AwsCredentials {
                access_key_id: "AKIA".into(),
                secret_access_key: SecretString::from("SECRET"),
                session_token: None,
            }));
            Box::new(
                S3BlobStager::new("bkt", "us-east-1", dummy_transport(), creds)
                    .with_endpoint_base_url(&server.base_url)
                    .with_part_size_unchecked(10),
            )
        } else {
            Box::new(
                GcsBlobStager::with_signer(
                    "bkt",
                    dummy_transport(),
                    Arc::new(NoAuthSigner::localhost()),
                )
                .with_api_base_url(&server.base_url)
                .with_part_size_unchecked(10),
            )
        };
        let result = stager.stage_jsonl(&ctx, &file, "job").await;
        let mut parts = parts.lock().unwrap().clone();
        if fail_part {
            assert!(result.is_err());
            assert!(
                parts.iter().any(|(n, body)| *n == 0 && body == b"aborted"),
                "upload not aborted"
            );
            continue;
        }
        assert_eq!(
            result.unwrap(),
            if s3 {
                "s3://bkt/job.jsonl"
            } else {
                "gs://bkt/job.jsonl"
            }
        );
        parts.sort();
        assert_eq!(parts.iter().map(|(n, _)| *n).collect::<Vec<_>>(), [1, 2, 3]);
        assert!(parts.iter().all(|(_, body)| body.len() <= 10));
        assert_eq!(
            parts.into_iter().flat_map(|(_, b)| b).collect::<Vec<_>>(),
            content
        );
    }
}

/// A stager that keeps what it is asked to stage, so tests can read the uploaded JSONL.
struct RecordingStager(std::sync::Mutex<Vec<String>>);

impl connectllm_core::BlobStager for RecordingStager {
    fn stage_jsonl<'a>(
        &'a self,
        _ctx: &'a CallContext,
        local_path: &'a std::path::Path,
        target_hint: &'a str,
    ) -> connectllm_core::BoxFuture<'a, Result<String, LlmError>> {
        Box::pin(async move {
            let body = std::fs::read_to_string(local_path).unwrap();
            self.0.lock().unwrap().push(body);
            Ok(format!("gs://b/in/{target_hint}.jsonl"))
        })
    }

    fn download_jsonl<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _uri: &'a str,
        _local_dest: &'a std::path::Path,
    ) -> connectllm_core::BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async { Err(LlmError::transient("not used")) })
    }
}

fn batch_row(custom_id: &str, model: &str) -> BatchItem {
    BatchItem {
        custom_id: custom_id.into(),
        request: ChatRequest::new(model, vec![Message::user(format!("row {custom_id}"))]),
    }
}

fn write_rows(path: &std::path::Path, rows: &[BatchItem]) {
    let mut text = String::new();
    for row in rows {
        text.push_str(&serde_json::to_string(row).unwrap());
        // Blank lines between rows are skipped.
        text.push_str("\n\n");
    }
    std::fs::write(path, text).unwrap();
}

#[tokio::test]
async fn staged_file_uploads_stream_rows_through_the_row_rules() {
    use super::common::TempDirGuard;
    use crate::batch::BatchRowRules;
    use crate::batch::staged::{Rows, upload};
    use connectllm_core::BatchCapabilities;

    let dir = TempDirGuard::new("staged_file");
    let file = dir.path().join("in.jsonl");
    let ctx = CallContext::pinned("ep", "m");
    let stager = RecordingStager(std::sync::Mutex::new(Vec::new()));
    let mut caps = BatchCapabilities::default();
    caps.max_items = Some(2);
    let encode =
        |item: &BatchItem| Ok(format!("{}|{}", item.custom_id, item.request.model.clone()));

    // A row without a model takes the submission's; the file and the same rows inline stage
    // the same bytes under the same name.
    write_rows(&file, &[batch_row("a", ""), batch_row("b", "m")]);
    let from_file = upload(
        &ctx,
        &stager,
        "key",
        Rows::File {
            path: &file,
            rules: BatchRowRules::new(&caps, "ep", "m"),
        },
        None,
        encode,
    )
    .await
    .unwrap();
    let inline = [batch_row("a", "m"), batch_row("b", "m")];
    let from_items = upload(&ctx, &stager, "key", Rows::Items(&inline), None, encode)
        .await
        .unwrap();
    assert_eq!(from_file, from_items);
    assert_eq!(*stager.0.lock().unwrap(), ["a|m\nb|m\n", "a|m\nb|m\n"]);

    for (rows, limit, expected) in [
        (
            vec![batch_row("a", ""), batch_row("a", "")],
            None,
            "unique nonempty custom IDs",
        ),
        (vec![batch_row(" ", "")], None, "unique nonempty custom IDs"),
        (
            vec![batch_row("a", "other")],
            None,
            "differs from submission model",
        ),
        (
            vec![batch_row("a", ""), batch_row("b", ""), batch_row("c", "")],
            None,
            "allows at most 2 batch items",
        ),
        (vec![batch_row("a", "")], Some(3), "exceeds byte limit"),
    ] {
        write_rows(&file, &rows);
        let err = upload(
            &ctx,
            &stager,
            "key",
            Rows::File {
                path: &file,
                rules: BatchRowRules::new(&caps, "ep", "m"),
            },
            limit,
            encode,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains(expected), "{err}");
    }
    assert_eq!(
        stager.0.lock().unwrap().len(),
        2,
        "a rejected file was staged"
    );

    std::fs::write(&file, "not json\n").unwrap();
    let err = upload(
        &ctx,
        &stager,
        "key",
        Rows::File {
            path: &file,
            rules: BatchRowRules::new(&caps, "ep", "m"),
        },
        None,
        encode,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("invalid BatchItem JSONL line"),
        "{err}"
    );
}

#[tokio::test]
async fn vertex_and_bedrock_stage_jsonl_files_without_loading_them() {
    use super::common::{MockHttpServer, MockResp, TempDirGuard};
    use crate::auth::NoAuthSigner;

    let dir = TempDirGuard::new("file_submit");
    let file = dir.path().join("in.jsonl");
    write_rows(&file, &[batch_row("r1", ""), batch_row("r2", "")]);
    let server = MockHttpServer::start(|r, _| {
        if r.target.ends_with("/batchPredictionJobs") {
            MockResp::json(
                200,
                json!({
                    "name": "projects/p/locations/us-central1/batchPredictionJobs/7",
                    "state": "JOB_STATE_PENDING",
                }),
            )
        } else if r.target.ends_with("/model-invocation-job") {
            MockResp::json(
                200,
                json!({"jobArn": "arn:aws:bedrock:us-east-1:1:model-invocation-job/j7"}),
            )
        } else {
            MockResp::text(404, "text/plain", format!("unexpected {}", r.target))
        }
    });
    let submit = |model: &str| {
        BatchSubmitRequest::new(
            model,
            BatchInput::JsonlPath { path: file.clone() },
            "idem-1",
        )
    };

    let vertex_stager = Arc::new(RecordingStager(std::sync::Mutex::new(Vec::new())));
    let vertex = VertexAdapter::new(
        "vertex",
        "p",
        "us-central1",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_url(&server.base_url)
    .with_blob_stager(vertex_stager.clone());
    let ctx = CallContext::pinned("vertex", "gemini-2.5-pro");
    vertex
        .submit_batch(&ctx, submit("gemini-2.5-pro"))
        .await
        .unwrap();
    let staged = vertex_stager.0.lock().unwrap().clone();
    let lines: Vec<serde_json::Value> = staged[0]
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["key"], "r1");
    assert!(lines[1]["request"]["contents"].is_array(), "{}", lines[1]);

    // Bedrock jobs need at least 100 records.
    let rows: Vec<BatchItem> = (0..100).map(|i| batch_row(&format!("r{i}"), "")).collect();
    write_rows(&file, &rows);
    let bedrock_stager = Arc::new(RecordingStager(std::sync::Mutex::new(Vec::new())));
    let bedrock = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_urls(&server.base_url, &server.base_url)
    .with_role_arn("arn:aws:iam::1:role/batch")
    .with_blob_stager(bedrock_stager.clone());
    let ctx = CallContext::pinned("bedrock", "anthropic.claude-sonnet-4-6");
    let job = bedrock
        .submit_batch(&ctx, submit("anthropic.claude-sonnet-4-6"))
        .await
        .unwrap();
    assert!(job.id.ends_with("j7"), "{}", job.id);
    let staged = bedrock_stager.0.lock().unwrap().clone();
    let lines: Vec<serde_json::Value> = staged[0]
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 100);
    assert_eq!(lines[99]["recordId"], "r99");
    assert!(
        lines[0]["modelInput"]["messages"].is_array(),
        "{}",
        lines[0]
    );

    // A file with a row for another model is rejected before anything is staged.
    write_rows(&file, &[batch_row("r1", "other-model")]);
    let err = bedrock
        .submit_batch(&ctx, submit("anthropic.claude-sonnet-4-6"))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("differs from submission model"),
        "{err}"
    );
    assert_eq!(bedrock_stager.0.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn bare_profile_only_claude_ids_map_to_the_regions_inference_profile() {
    use super::common::{MockHttpServer, MockResp};
    use crate::auth::NoAuthSigner;
    use connectllm_core::ChatModel;

    let server = MockHttpServer::start(|_, _| {
        MockResp::json(
            200,
            json!({
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1},
            }),
        )
    });
    let adapter = |region: &str| {
        BedrockConverseAdapter::new(
            "bedrock",
            region,
            dummy_transport(),
            Arc::new(NoAuthSigner::localhost()),
        )
        .with_base_urls(&server.base_url, &server.base_url)
    };
    let req = |model: &str| ChatRequest::new(model, vec![Message::user("hi")]);
    let ctx = |model: &str, policy| CallContext::pinned("bedrock", model).with_degradation(policy);
    let last_path = || {
        server
            .requests
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .target
            .clone()
    };

    // Strict (the default) names the profile to use and sends nothing.
    let opus = "anthropic.claude-opus-4-7";
    let err = adapter("us-east-1")
        .chat(&ctx(opus, DegradationPolicy::Strict), req(opus))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, LlmError::UnsupportedCapability { capability, .. } if capability.contains("`us.anthropic.claude-opus-4-7`")),
        "{err:?}"
    );
    assert!(server.requests.lock().unwrap().is_empty());

    // Otherwise the geographic profile for the Region is invoked, with a warning.
    for (region, model, invoked) in [
        ("us-west-2", opus, "us.anthropic.claude-opus-4-7"),
        ("eu-central-1", opus, "eu.anthropic.claude-opus-4-7"),
        ("ap-northeast-1", opus, "jp.anthropic.claude-opus-4-7"),
        (
            "ap-south-1",
            "anthropic.claude-haiku-4-5-20251001-v1:0",
            "in.anthropic.claude-haiku-4-5-20251001-v1:0",
        ),
        ("ca-central-1", opus, "us.anthropic.claude-opus-4-7"),
        (
            "ca-central-1",
            "anthropic.claude-sonnet-5-5",
            "ca.anthropic.claude-sonnet-5-5",
        ),
    ] {
        let resp = adapter(region)
            .chat(&ctx(model, DegradationPolicy::WarnAndDrop), req(model))
            .await
            .unwrap();
        assert_eq!(
            last_path(),
            format!("/model/{}/converse", invoked.replace(':', "%3A"))
        );
        assert!(
            resp.meta.warnings.iter().any(|w| w.contains(invoked)),
            "{:?}",
            resp.meta.warnings
        );
    }

    // In-Region exceptions, profile ids and other models are sent as given.
    for (region, model) in [
        ("eu-west-2", "anthropic.claude-sonnet-4-6"),
        ("eu-west-2", "anthropic.claude-opus-5-5"),
        ("us-east-1", "us.anthropic.claude-opus-4-7"),
        ("us-east-1", "global.anthropic.claude-opus-4-7"),
        ("us-east-1", "amazon.nova-pro-v1:0"),
    ] {
        adapter(region)
            .chat(&ctx(model, DegradationPolicy::Strict), req(model))
            .await
            .unwrap();
        assert_eq!(
            last_path(),
            format!("/model/{}/converse", model.replace(':', "%3A")),
            "{region} {model}"
        );
    }
    // `claude-opus-5-5` is not taken for `claude-opus-5`, whose exception is elsewhere.
    let err = adapter("ap-northeast-2")
        .chat(
            &ctx("anthropic.claude-opus-5-5", DegradationPolicy::WarnAndDrop),
            req("anthropic.claude-opus-5-5"),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("global."), "{err}");

    // A Region with no geographic profile for the model fails, pointing at `global.`.
    let err = adapter("sa-east-1")
        .chat(&ctx(opus, DegradationPolicy::WarnAndDrop), req(opus))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("global.anthropic.claude-opus-4-7"),
        "{err}"
    );
}

#[test]
fn eventstream_keeps_partial_tail_and_returns_frames_before_an_error() {
    use crate::protocols::bedrock::{AwsEventStreamDecoder, encode_event_stream_message};
    let frame = encode_event_stream_message(&[], b"payload");
    let mut decoder = AwsEventStreamDecoder::new();
    let mut chunk = frame.repeat(128);
    chunk.extend_from_slice(&frame[..13]);
    let (frames, error) = decoder.push_bytes(&chunk);
    assert_eq!(frames.len(), 128);
    assert!(error.is_none());
    assert!(!decoder.is_empty());
    let mut corrupt = frame.clone();
    corrupt[12] ^= 1;
    let (frames, error) = decoder.push_bytes(&[&frame[13..], &corrupt].concat());
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].payload, b"payload");
    assert!(error.is_some());
    assert!(decoder.is_empty());
}
