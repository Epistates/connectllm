use connectllm_core::{
    BatchInput, BatchItem, BatchJob, BatchModel, BatchState, BatchSubmitRequest, BoxFuture,
    BoxStream, CallContext, CancellationToken, ChatModel, ChatRequest, ChatResponse, ContentBlock,
    ErrorDisposition, FinishReason, LlmError, Message, ModelCapabilities, ResponseMeta,
    StreamEvent, Usage,
};
use connectllm_engine::batch::LocalBatchSpool;
use futures_util::StreamExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;

/// Each row waits for one permit, so a test can release rows one at a time.
struct GatedChat {
    gate: Arc<Semaphore>,
}

impl ChatModel for GatedChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            tokio::select! {
                _ = ctx.cancel.cancelled() => return Err(LlmError::Cancelled),
                permit = self.gate.acquire() => permit.unwrap().forget(),
            }
            EchoChat.chat(ctx, req).await
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

fn batch_request(key: &str, rows: usize) -> BatchSubmitRequest {
    BatchSubmitRequest::new(
        "m",
        BatchInput::Inline {
            items: (0..rows)
                .map(|i| BatchItem {
                    custom_id: format!("row-{i}"),
                    request: ChatRequest::new("m", vec![Message::user(format!("row {i}"))]),
                })
                .collect(),
        },
        key,
    )
}

async fn wait_for(spool: &LocalBatchSpool, id: &str, done: impl Fn(&BatchJob) -> bool) -> BatchJob {
    let ctx = CallContext::pinned("local", "m");
    for _ in 0..200 {
        let job = spool.batch_status(&ctx, id).await.unwrap();
        if done(&job) {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("job {id} never reached the expected state");
}

struct EchoChat;

impl ChatModel for EchoChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            Ok({
                let mut resp = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_model = req.model;
                    meta
                };
                resp
            })
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

fn temp_spool_dir(tag: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("connectllm_spool_{tag}_{nonce}"))
}

#[tokio::test]
async fn job_ids_outside_the_generated_format_are_rejected() {
    let dir = temp_spool_dir("traversal");
    let spool = LocalBatchSpool::new("local", Arc::new(EchoChat), dir.join("spool"), 1);
    // A manifest outside the spool that a traversal id would otherwise read.
    let outside = dir.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(
        outside.join("manifest.json"),
        r#"{"id":"x","endpoint":"local","state":"completed","total":0,"completed":0,"failed":0}"#,
    )
    .unwrap();
    let ctx = CallContext::pinned("local", "m");
    for bad in [
        "../outside",
        "local_batch_0123456789ab_1/../../outside",
        "/etc",
        "local_batch_zzzzzzzzzzzz_1",
        "local_batch_0123456789ab_",
        "",
    ] {
        let err = spool.batch_status(&ctx, bad).await.unwrap_err();
        assert!(
            matches!(&err, LlmError::InvalidRequest { message, .. } if message.contains("invalid local batch job id")),
            "{bad}: {err:?}"
        );
        assert!(spool.stream_batch_results(&ctx, bad).await.is_err());
        assert!(spool.cancel_batch(&ctx, bad).await.is_err());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn job_outlives_the_submitting_call_and_counts_update_per_row() {
    let dir = temp_spool_dir("lifetime");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let submit_cancel = CancellationToken::new();
    let ctx = CallContext::pinned("local", "m").with_cancel(submit_cancel.clone());
    let job = spool
        .submit_batch(&ctx, batch_request("lifetime", 2))
        .await
        .unwrap();
    // The caller's request finishing (and cancelling its token) must not cancel the job.
    submit_cancel.cancel();
    drop(ctx);

    gate.add_permits(1);
    let after_one = wait_for(&spool, &job.id, |j| j.completed == 1).await;
    assert_eq!(after_one.state, BatchState::InProgress);

    gate.add_permits(1);
    let done = wait_for(&spool, &job.id, |j| j.state == BatchState::Completed).await;
    assert_eq!((done.completed, done.failed), (2, 0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_row_that_cannot_be_written_counts_as_failed() {
    let dir = temp_spool_dir("write_fail");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("write-fail", 2))
        .await
        .unwrap();

    gate.add_permits(1);
    wait_for(&spool, &job.id, |j| j.completed == 1).await;
    // Make the results file unwritable for the second row.
    let results = dir.join(&job.id).join("results.jsonl");
    std::fs::remove_file(&results).unwrap();
    std::fs::create_dir(&results).unwrap();

    gate.add_permits(1);
    let done = wait_for(&spool, &job.id, |j| j.state == BatchState::Completed).await;
    assert_eq!((done.completed, done.failed), (1, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn manifest_left_in_progress_by_a_dead_process_is_marked_failed() {
    let dir = temp_spool_dir("orphan");
    let job_id = "local_batch_0123456789ab_42";
    let job_dir = dir.join(job_id);
    std::fs::create_dir_all(&job_dir).unwrap();
    std::fs::write(
        job_dir.join("manifest.json"),
        format!(
            r#"{{"id":"{job_id}","endpoint":"local","state":"in_progress","total":5,"completed":2,"failed":0}}"#
        ),
    )
    .unwrap();
    std::fs::write(job_dir.join("results.jsonl"), b"").unwrap();

    let spool = LocalBatchSpool::new("local", Arc::new(EchoChat), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool.batch_status(&ctx, job_id).await.unwrap();
    assert_eq!(job.state, BatchState::Failed);
    assert_eq!((job.completed, job.failed), (2, 3));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn concurrent_submits_with_one_idempotency_key_create_one_job() {
    let dir = temp_spool_dir("idem_race");
    let spool = LocalBatchSpool::new("local", Arc::new(EchoChat), &dir, 2);
    let submits = (0..12).map(|_| {
        let spool = spool.clone();
        tokio::spawn(async move {
            let ctx = CallContext::pinned("local", "m");
            spool.submit_batch(&ctx, batch_request("same-key", 1)).await
        })
    });
    let ids: std::collections::HashSet<String> = futures_util::future::join_all(submits)
        .await
        .into_iter()
        .map(|r| r.unwrap().unwrap().id)
        .collect();
    assert_eq!(ids.len(), 1, "{ids:?}");
    let job_dirs = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("local_batch_"))
        .count();
    assert_eq!(job_dirs, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

struct SpoolTestChat {
    delay: Duration,
}

impl ChatModel for SpoolTestChat {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some({
            let mut caps = ModelCapabilities::default();
            caps.local = true;
            caps.zdr = true;
            caps
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            if !self.delay.is_zero() {
                tokio::select! {
                    biased;
                    _ = ctx.cancel.cancelled() => return Err(LlmError::Cancelled),
                    _ = tokio::time::sleep(self.delay) => {}
                }
            }
            let prompt = match req.messages.first().and_then(|m| m.content.first()) {
                Some(ContentBlock::Text { text, .. }) => text.clone(),
                _ => String::new(),
            };
            if prompt.contains("OVERFLOW") {
                return Err(LlmError::ContextOverflow {
                    message: "too big".into(),
                    limit: Some(4096),
                    requested: Some(9000),
                    provenance: Default::default(),
                });
            }
            Ok({
                let mut resp = ChatResponse::new(
                    Message::assistant(format!("echo:{prompt}")),
                    FinishReason::Stop,
                );
                resp.usage = {
                    let mut usage = Usage::default();
                    usage.input_tokens = 5;
                    usage.output_tokens = 3;
                    usage
                };
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = "local".into();
                    meta.resolved_protocol = "local".into();
                    meta.resolved_model = req.model;
                    meta
                };
                resp
            })
        })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn local_batch_spool_executes_idempotently_streams_dlq_and_cancels() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("connectllm_spool_test_{nonce}"));

    let spool = LocalBatchSpool::new(
        "local",
        Arc::new(SpoolTestChat {
            delay: Duration::ZERO,
        }),
        &dir,
        2,
    );
    let ctx = CallContext::pinned("local", "qwen3");
    let req = BatchSubmitRequest::new(
        "qwen3",
        BatchInput::Inline {
            items: vec![
                BatchItem {
                    custom_id: "r1".into(),
                    request: ChatRequest::new("qwen3", vec![Message::user("good row")]),
                },
                BatchItem {
                    custom_id: "r2".into(),
                    request: ChatRequest::new("qwen3", vec![Message::user("OVERFLOW row")]),
                },
            ],
        },
        "spool-idem-1",
    );

    let job = spool.submit_batch(&ctx, req.clone()).await.unwrap();
    // Idempotent resubmit returns identical job ID.
    let mut changed = req.clone();
    changed.model = "a-different-model".into();
    let job_again = spool.submit_batch(&ctx, req).await.unwrap();
    assert!(job_again.reused);
    assert!(spool.submit_batch(&ctx, changed).await.is_err());
    assert_eq!(job.id, job_again.id);

    // Poll until completed
    let mut final_job = job.clone();
    for _ in 0..50 {
        final_job = spool.batch_status(&ctx, &job.id).await.unwrap();
        if final_job.state == BatchState::Completed {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(final_job.state, BatchState::Completed);
    assert_eq!(final_job.completed, 1);
    assert_eq!(final_job.failed, 1);

    let mut stream = spool.stream_batch_results(&ctx, &job.id).await.unwrap();
    let mut outcomes = Vec::new();
    while let Some(item) = stream.next().await {
        outcomes.push(item.unwrap());
    }
    assert_eq!(outcomes.len(), 2);
    let r1 = outcomes.iter().find(|o| o.custom_id == "r1").unwrap();
    assert_eq!(r1.result.as_ref().unwrap().text(), "echo:good row");
    let r2 = outcomes.iter().find(|o| o.custom_id == "r2").unwrap();
    assert_eq!(r2.error_disposition, Some(ErrorDisposition::DeadLetterRow));

    // Cancellation test
    let slow_spool = LocalBatchSpool::new(
        "local",
        Arc::new(SpoolTestChat {
            delay: Duration::from_secs(5),
        }),
        &dir,
        1,
    );
    let slow_job = slow_spool
        .submit_batch(
            &ctx,
            BatchSubmitRequest::new(
                "qwen3",
                BatchInput::Inline {
                    items: vec![BatchItem {
                        custom_id: "slow-1".into(),
                        request: ChatRequest::new("qwen3", vec![Message::user("wait")]),
                    }],
                },
                "spool-cancel-1",
            ),
        )
        .await
        .unwrap();

    let cancelling = slow_spool.cancel_batch(&ctx, &slow_job.id).await.unwrap();
    assert!(matches!(
        cancelling.state,
        BatchState::Cancelling | BatchState::Cancelled
    ));
    let mut cancelled_job = cancelling;
    for _ in 0..50 {
        cancelled_job = slow_spool.batch_status(&ctx, &slow_job.id).await.unwrap();
        if cancelled_job.state == BatchState::Cancelled {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(cancelled_job.state, BatchState::Cancelled);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn checked_results_reconcile_the_submission_manifest_at_eof() {
    use connectllm_engine::{Client, EndpointEntry};
    let dir = temp_spool_dir("manifest");
    let spool = Arc::new(LocalBatchSpool::new("local", Arc::new(EchoChat), &dir, 1));
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("manifest", 1))
        .await
        .unwrap();
    wait_for(&spool, &job.id, |j| j.state == BatchState::Completed).await;
    let mut endpoint = EndpointEntry::custom("local", "test");
    endpoint.batch = Some(spool);
    let client = Client::builder().register_endpoint(endpoint).build();
    let mut rows = client
        .stream_batch_results_checked(&ctx, "local", &job.id, ["row-0".into(), "row-1".into()])
        .await
        .unwrap();
    assert_eq!(rows.next().await.unwrap().unwrap().custom_id, "row-0");
    assert!(
        rows.next()
            .await
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("missing 1")
    );
    assert!(rows.next().await.is_none());
    let mut rows = client
        .stream_batch_results_checked(&ctx, "local", &job.id, ["other".into()])
        .await
        .unwrap();
    assert!(rows.next().await.unwrap().is_err());
    assert!(
        client
            .stream_batch_results_checked(&ctx, "local", &job.id, ["row-0".into(), "row-0".into()])
            .await
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn diligence_second_handle_cancels_local_batch() {
    let dir = temp_spool_dir("two-handles");
    let gate = Arc::new(Semaphore::new(0));
    let runner = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let other = LocalBatchSpool::new("local", Arc::new(EchoChat), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = runner
        .submit_batch(&ctx, batch_request("test", 3))
        .await
        .unwrap();
    let ack = other.cancel_batch(&ctx, &job.id).await;
    gate.add_permits(3);
    let done = wait_for(&runner, &job.id, |j| {
        matches!(
            j.state,
            BatchState::Cancelled | BatchState::Completed | BatchState::Failed
        )
    })
    .await;
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        ack.is_err() || done.state == BatchState::Cancelled,
        "ack={:?} final={:?} completed={}",
        ack.unwrap().state,
        done.state,
        done.completed
    );
}

#[tokio::test]
async fn a_panicking_worker_never_produces_a_completed_job() {
    let dir = temp_spool_dir("panic");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("panic", 1))
        .await
        .unwrap();
    gate.close(); // GatedChat unwraps the closed semaphore, panicking in the spawned worker.
    let done = wait_for(&spool, &job.id, |j| {
        matches!(j.state, BatchState::Failed | BatchState::Completed)
    })
    .await;
    assert_eq!(
        (done.state, done.completed, done.failed),
        (BatchState::Failed, 0, 1)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The final manifest write fails, but the row's result is already in `results.jsonl`, so
/// reconciliation counts it as completed rather than failed.
#[tokio::test]
async fn failed_final_manifest_write_reconciles_from_the_stored_rows() {
    let dir = temp_spool_dir("rename");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("rename", 1))
        .await
        .unwrap();
    let root = dir.join(&job.id);
    let path = root.join("manifest.json");
    let backup = root.join("original.json");
    std::fs::rename(&path, &backup).unwrap();
    std::fs::create_dir(&path).unwrap();
    gate.add_permits(1);
    let runner = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.join("runner.lock"))
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while runner.try_lock().is_err() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    drop(runner);
    std::fs::remove_dir(&path).unwrap();
    std::fs::rename(backup, &path).unwrap();
    let done = spool.batch_status(&ctx, &job.id).await.unwrap();
    assert_eq!(
        (done.state, done.completed, done.failed),
        (BatchState::Completed, 1, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cancellation_from_a_different_process_is_explicitly_unsupported() {
    let ctx = CallContext::pinned("local", "m");
    if let Some(path) = std::env::var_os("CONNECTLLM_TEST_OTHER_SPOOL_JOB") {
        let root = PathBuf::from(path);
        let other = LocalBatchSpool::new("local", Arc::new(EchoChat), root.parent().unwrap(), 1);
        let result = other
            .cancel_batch(&ctx, root.file_name().unwrap().to_str().unwrap())
            .await;
        assert!(matches!(
            result,
            Err(LlmError::UnsupportedCapability { .. })
        ));
        return;
    }
    let dir = temp_spool_dir("other-process");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate }), &dir, 1);
    let job = spool
        .submit_batch(&ctx, batch_request("other-process", 1))
        .await
        .unwrap();
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "cancellation_from_a_different_process_is_explicitly_unsupported",
        ])
        .env("CONNECTLLM_TEST_OTHER_SPOOL_JOB", dir.join(&job.id))
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stdout)
    );
    assert_eq!(
        spool.batch_status(&ctx, &job.id).await.unwrap().state,
        BatchState::InProgress
    );
    spool.cancel_batch(&ctx, &job.id).await.unwrap();
    wait_for(&spool, &job.id, |j| j.state == BatchState::Cancelled).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rows_written_after_the_last_checkpoint_are_counted_after_a_crash() {
    let dir = temp_spool_dir("crash_rows");
    let ok = serde_json::to_string(&connectllm_core::BatchRowOutcome::success(
        "row-0",
        ChatResponse::new(Message::assistant("ok"), FinishReason::Stop),
    ))
    .unwrap();
    let failed = serde_json::to_string(&connectllm_core::BatchRowOutcome::failure(
        "row-1",
        "too big",
        ErrorDisposition::DeadLetterRow,
    ))
    .unwrap();
    for (total, state, counts) in [
        (3, BatchState::Failed, (1, 2)),
        (2, BatchState::Completed, (1, 1)),
    ] {
        let job_id = format!("local_batch_0123456789ab_{total}");
        let job_dir = dir.join(&job_id);
        std::fs::create_dir_all(&job_dir).unwrap();
        std::fs::write(
            job_dir.join("manifest.json"),
            format!(
                r#"{{"id":"{job_id}","endpoint":"local","state":"in_progress","total":{total},"completed":0,"failed":0}}"#
            ),
        )
        .unwrap();
        // Two rows the manifest never counted, then a torn write.
        let results = format!("{ok}\n{failed}\n{{\"custom_id\":\"row-2\",\"res");
        std::fs::write(job_dir.join("results.jsonl"), results).unwrap();

        let spool = LocalBatchSpool::new("local", Arc::new(EchoChat), &dir, 1);
        let ctx = CallContext::pinned("local", "m");
        let job = spool.batch_status(&ctx, &job_id).await.unwrap();
        assert_eq!((job.state, (job.completed, job.failed)), (state, counts));
        // The torn line is cut off, so every remaining row reads back.
        let rows: Vec<_> = spool
            .stream_batch_results(&ctx, &job_id)
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(Result::is_ok), "{rows:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Cancels its own job (the row context carries the job's token) and then succeeds, like a
/// cancel that arrives after the last row finished.
struct CancelsThenSucceeds;

impl ChatModel for CancelsThenSucceeds {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        ctx.cancel.cancel();
        EchoChat.chat(ctx, req)
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn a_cancel_after_the_last_row_leaves_the_job_completed() {
    let dir = temp_spool_dir("late_cancel");
    let spool = LocalBatchSpool::new("local", Arc::new(CancelsThenSucceeds), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("late-cancel", 1))
        .await
        .unwrap();
    let done = wait_for(&spool, &job.id, |j| {
        matches!(
            j.state,
            BatchState::Completed | BatchState::Cancelled | BatchState::Failed
        )
    })
    .await;
    assert_eq!(
        (done.state, done.completed, done.failed),
        (BatchState::Completed, 1, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn results_of_a_running_job_end_with_a_partial_error() {
    let dir = temp_spool_dir("partial");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("partial", 2))
        .await
        .unwrap();
    gate.add_permits(1);
    wait_for(&spool, &job.id, |j| j.completed == 1).await;
    let rows: Vec<_> = spool
        .stream_batch_results(&ctx, &job.id)
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[0].as_ref().unwrap().custom_id, "row-0");
    assert!(
        matches!(&rows[1], Err(LlmError::Transient { message, .. }) if message.contains("partial")),
        "{rows:?}"
    );

    gate.add_permits(1);
    wait_for(&spool, &job.id, |j| j.state == BatchState::Completed).await;
    let rows: Vec<_> = spool
        .stream_batch_results(&ctx, &job.id)
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(Result::is_ok), "{rows:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn results_missing_committed_rows_end_with_an_error() {
    let dir = temp_spool_dir("truncated");
    let gate = Arc::new(Semaphore::new(0));
    let spool = LocalBatchSpool::new("local", Arc::new(GatedChat { gate: gate.clone() }), &dir, 1);
    let ctx = CallContext::pinned("local", "m");
    let job = spool
        .submit_batch(&ctx, batch_request("truncated", 3))
        .await
        .unwrap();
    gate.add_permits(2);
    wait_for(&spool, &job.id, |j| j.completed == 2).await;

    // Cut the results file back to its first row: the job has recorded two.
    let results = dir.join(&job.id).join("results.jsonl");
    let text = std::fs::read_to_string(&results).unwrap();
    let first = text.split_inclusive('\n').next().unwrap().to_string();
    std::fs::write(&results, &first).unwrap();
    let rows: Vec<_> = spool
        .stream_batch_results(&ctx, &job.id)
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows[0].is_ok(), "{rows:?}");
    assert!(
        matches!(&rows[1], Err(LlmError::Transient { message, .. }) if message.contains("missing")),
        "{rows:?}"
    );

    // An emptied file of a finished job is caught the same way.
    gate.add_permits(1);
    wait_for(&spool, &job.id, |j| j.state == BatchState::Completed).await;
    std::fs::write(&results, "").unwrap();
    let rows: Vec<_> = spool
        .stream_batch_results(&ctx, &job.id)
        .await
        .unwrap()
        .collect()
        .await;
    assert!(
        matches!(&rows[..], [Err(LlmError::Transient { message, .. })] if message.contains("missing")),
        "{rows:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Records the request ID and deadline each row's call context carries.
struct RecordsContext(std::sync::Mutex<Vec<(String, bool)>>);

impl ChatModel for RecordsContext {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        None
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        self.0
            .lock()
            .unwrap()
            .push((ctx.request_id.clone(), ctx.deadline.is_some()));
        EchoChat.chat(ctx, req)
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async { Err(LlmError::Cancelled) })
    }
}

#[tokio::test]
async fn rows_get_their_own_request_id_and_no_submit_deadline() {
    let dir = temp_spool_dir("row_ctx");
    let chat = Arc::new(RecordsContext(std::sync::Mutex::new(Vec::new())));
    let spool = LocalBatchSpool::new("local", chat.clone(), &dir, 1);
    let ctx = CallContext::pinned("local", "m")
        .with_request_id("submit-1")
        .with_deadline(std::time::Instant::now() + Duration::from_millis(1));
    let job = spool
        .submit_batch(&ctx, batch_request("row-ctx", 2))
        .await
        .unwrap();
    wait_for(&spool, &job.id, |j| j.state == BatchState::Completed).await;
    let mut seen = chat.0.lock().unwrap().clone();
    seen.sort();
    assert_eq!(
        seen,
        vec![
            (format!("{}-0", job.id), false),
            (format!("{}-1", job.id), false)
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Throughput of the spool's own bookkeeping, with an instant model: run it with
/// `cargo test --release -p connectllm-engine --features batch --test local_batch_spool -- --ignored --nocapture`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "throughput measurement"]
async fn spool_throughput_with_an_instant_model() {
    let rows = 20_000;
    let dir = temp_spool_dir("throughput");
    let spool = LocalBatchSpool::new("local", Arc::new(EchoChat), &dir, 64);
    let ctx = CallContext::pinned("local", "m");
    let started = std::time::Instant::now();
    let job = spool
        .submit_batch(&ctx, batch_request("throughput", rows))
        .await
        .unwrap();
    let done = loop {
        let job = spool.batch_status(&ctx, &job.id).await.unwrap();
        if matches!(job.state, BatchState::Completed | BatchState::Failed) {
            break job;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    let elapsed = started.elapsed();
    eprintln!(
        "{rows} rows in {elapsed:?}: {:.0} rows/s",
        rows as f64 / elapsed.as_secs_f64()
    );
    assert_eq!(
        (done.state, done.completed),
        (BatchState::Completed, rows as u64)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
