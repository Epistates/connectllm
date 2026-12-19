# ConnectLLM 0.2.1 support matrix

What each operation and provider path supports in 0.2.1, and how it is guarded. The test suite
runs offline against recorded fixtures, loopback services and SQLite. Live provider round trips
are opt-in [smoke tests](providers-and-auth.md#skippable-live-provider-smoke-tests) and are not
part of CI. A model's advertised capabilities, account, region and deployment can further
restrict the adapter. See [provider setup](providers-and-auth.md) and [HTTP routes](gateway.md).

## Operations and policy

| Path | Routing and policy | Spend and concurrency | Retry and middleware |
| --- | --- | --- | --- |
| SDK chat and chat streams | Pinned or smart, placement, PII | Estimated reservation and settlement, optional semaphore | Custom chat middleware, optional VCR, pre-output retry and failover |
| SDK embeddings and rerank | One eligible endpoint, placement, PII | Usage or estimate, optional semaphore | Single dispatch |
| SDK token count | One eligible endpoint, placement, PII | Free, optional semaphore | Single dispatch |
| SDK batch submit | Selected endpoint and operation retention, row checks | Full-rate estimate under a cap, optional semaphore | Single submission, no generic replay |
| Batch status, cancellation, results, discovery and lifecycle | Caller selects the endpoint or requests inventory | No generation reservation | Dedicated operations |
| SDK raw HTTP | Explicit endpoint, transport signer and host checks | Caller owns billing, routing and content policy | Bypasses the chat chain |
| Gateway native chat | One matching raw target, gateway key, placement and PII checks | Gateway metering and server limits | No SDK chat retry |
| Gateway translated chat | Gateway checks, then SDK chat | Gateway metering and server limits | SDK chat retry policy |

`Client` operations honor the cancellation token and optional `CallContext::with_deadline`.
Deadlines use a monotonic instant, include queueing and apply when polling streams. They return
`LlmError::Cancelled`. Cancellation cannot undo a remote operation already accepted. A custom
backend must cooperate with cancellation. Use `with_retries(false)` to suppress automatic chat
retry and failover. Each candidate dispatch consumes an attempt, including failover before
the first stream event. A credential refresh on HTTP 401 is a separate transport behavior.

Budget quotes apply placement, PII, endpoint and model restrictions before taking the
highest candidate estimate. Automatic routing can narrow the list further during discovery.
Concurrent requests share a refresh per endpoint during normal caching. An embedding-only
listing excludes that model from automatic chat. A listing with neither operation flagged
retains unknown support. Explicit SDK pins and chains bypass membership checks.

Embedding responses must have the requested row count and consistent, finite, nonempty
vectors. Requested dimensions must be positive and match the result. Bedrock dimension
selection is limited to Titan Embed Text v2. A malformed generation or embedding success
can still incur spend. Inspect the usage in `LlmError::provenance()` before resubmitting.

The default SDK budget is uncapped. Shared budget guards share balances across clients while
each client uses its own catalog and endpoint billing policy. Custom chat interceptors run
before the quote. Use `ClientBuilder::try_build` to reject duplicate registrations. The
compatibility `build` method retains replacement semantics. Use `GatewayConfig::validate`
before applying a configuration in an embedded server.

## Provider and route boundaries

| Family and feature | Implemented paths | Boundaries to validate before deployment |
| --- | --- | --- |
| OpenAI Responses, `openai` | Native Responses chat, SSE, input count, discovery and optional batch | Batches run `/v1/responses` lines. Embeddings use Chat compatibility. No gateway response retrieval or cancellation. |
| OpenAI Chat, Azure and compatible hosts, `openai` | Chat, SSE, embedding, discovery and optional batch | Hosts differ by operation. Gateway embedding accepts text and float vectors. Azure Entra is an SDK option. |
| Anthropic, `anthropic` | Messages, SSE, thinking, caching, tools, count and optional batch | Check signed reasoning and tool continuations on the exact deployed model. Native server tools differ from client functions. |
| Gemini, `gemini` | Generation, SSE, count, embeddings, discovery and optional batch | Gateway `embedContent` rejects unsupported multipart and task options. |
| Gemini Interactions, `gemini-interactions` | Chat and SSE through `/interactions`, background interactions, discovery and pass-through | Opt-in; no embeddings, count or batch (use `gemini`). Not stored unless asked or run in the background. No completion windows. A dropped foreground stream is a retryable error rather than a resume; a background stream resumes after a numeric `event_id` only. |
| Vertex, `vertex` | Gemini-compatible chat, count, embedding, discovery and optional batch | Staged files and results need GCS configuration. Verify retention separately for batch. |
| Bedrock, `bedrock` | Converse, EventStream, embedding, rerank, count, discovery and optional batch | No native gateway ingress. Batch requires a role and staging for local input and result download. |
| Local runtimes, `local` | Discovery, chat and runtime-dependent lifecycle, counts, embeddings and rerank | llama.cpp and vLLM do not provide load/unload here. Remote runtimes require explicit trust. |
| In-process and extensions | Custom adapters, schema parsing, optional Tower, HF cache and VCR | Tower wraps unary chat. MCP configuration alone does not execute tools. |

Native chat relays provider frames while observing terminal events for accounting. A stream
can fail after HTTP 200. Inspect both `http.response.status_code` and
`connectllm.completion_status` in OTLP. Translation supports a common subset. Extra events
such as citations can be retained in `ChatResponse.raw.stream_events` without being representable
on another wire protocol. Use `require_native_chat` when native semantics are required. It
rejects translation, including routes that need a model rewrite. It does not guarantee identical
request bytes or validate every vendor extension.

## Batch integrity and recovery

- Enable `batch` alongside the provider feature. Submit unique nonempty custom IDs and one
  resolved model. The SDK snapshots portable JSONL once with a 256 MiB input limit, reading it
  row by row into a private temporary copy; that copy, not the caller's file, is checked,
  priced and submitted. Vertex AI and Bedrock stream the copy into staging one row at a time;
  other providers decode the rows and serialize the provider request, which needs additional
  memory. Lower provider limits still apply.
  External URIs cannot be inspected for content or quantity. A capped submission rejects them.
- Use a tenant-specific spool or storage prefix and a stable, tenant-scoped idempotency key.
  The local spool checks content and locks the runner. A reused job incurs no second settlement.
  Only the submitting spool and its clones can cancel a running job. A separately opened
  spool returns `UnsupportedCapability`. Worker panics fail the job. After a final manifest
  write failure, restore storage access and check status to reconcile the orphan.
  A remote display name does not guarantee deduplication. Retain the provider job ID and check
  uncertain submissions before retrying.
- Persist the submitted ID manifest. Pass those IDs to `Client::stream_batch_results_checked`
  and **consume to EOF**. Missing, unexpected or duplicate rows fail reconciliation. Handle
  failed row outcomes separately from stream errors. Stage downstream changes until the
  manifest is complete. The ordinary result stream cannot prove membership without that input.
- Budget memory and disk separately for staging. Staged input is written to a temporary file.
  The S3 and GCS stagers upload a file up to the part size (64 MiB by default) in one request
  and a larger one as a multipart upload, holding one part in memory at a time. S3 requests
  sign a body hash the stager computes, so bodies are not copied for signing. Results are
  listed and then read one shard at a time, so rows stream before later shards are fetched.
  Reconciliation retains row IDs. Include concurrent jobs when sizing buffers and spool capacity.
- S3 and GCS retrieval enumerate JSONL shards across listing pages. OpenAI exposes both
  result and error files. Every provider reader rejects a row without an ID or with a repeated
  one, and at EOF checks the row count against the provider's: OpenAI and Anthropic request
  counts, Gemini `batchStats`, Vertex `completionStats` and the Bedrock `manifest.json.out`.
  Exercise the destination bucket policy, interruptions and mixed outcomes against the
  deployed service before accepting a production workload.
- A failed row's disposition follows its cause. Throttled (`429`, `RESOURCE_EXHAUSTED`,
  `ThrottlingException`), server-side (`5xx`, `UNAVAILABLE`) and expired rows are
  `RetryAfter`; cancelled rows are `Cancelled`; invalid rows and unrecognized failures are
  `DeadLetterRow`. One failed row never halts the pipeline.
- Provider specifics. OpenAI accepts only the `24h` completion window. Vertex AI rows carry
  their ID in the echoed top-level `key`, rows come back in any order, and the
  `incremental_predictions/` copies are read only when the final `predictions.jsonl` is
  missing. Bedrock jobs use the `Converse` invocation type, need 100 to 100,000 records by
  default (`with_batch_max_records` follows a changed quota) and at most 1 GB of staged input,
  and their results are read from the job's own `{output prefix}/{job ID}/` directory.
- The local spool appends rows through one handle per job and checkpoints at least every
  4,096 rows or 250 ms: the results file is synced, then the manifest is replaced through a
  synced temporary file and a directory sync. Status counts are as of the last checkpoint.
  Results of a running job end with a `Transient` error saying they are partial. Results that
  hold fewer succeeded rows than the job has recorded end with a `Transient` error saying rows
  are missing from the file, so a truncated or replaced results file never reads as short. After a
  crash, status reconciles the job from its results file: stored rows count by their result,
  a torn last line is cut off, and a job whose every row is stored is `Completed`. Rows run
  with their own context: no submit deadline and the request ID `{job_id}-{row}`.

## Verification

The regression suite covers parallel tool replay, shared attempt limits, discovery fan-out,
lifetime spend, missing usage, malformed embeddings, shard completeness, tenant boundaries,
retention, stream termination, ledger migration, pending spend, reconciliation, rounding,
discovery visibility, rate-window expiry and the packaged examples. See
[gateway operations](gateway.md#upgrading-and-recovering-a-ledger) before opening an old database.

```sh
cargo test --workspace --locked --all-features
cargo test --workspace --locked
cargo test --locked -p connectllm-engine --no-default-features
cargo test --locked -p connectllm --no-default-features --doc
cargo test --locked -p connectllm --no-default-features --features openai --doc
cargo run --locked -p connectllm-cli -- conformance
cargo build --release --locked -p connectllm-cli
python3 scripts/gateway_recovery.py target/release/connectllm
```

`scripts/gateway_recovery.py` drives a release binary against a loopback fixture: it checks
spend settlement, a SIGTERM drain, recovery from a restored SQLite backup, and that an abrupt
stop mid-request leaves a hold that prevents overspend on restart.

Before relying on the gateway in production, exercise concurrent tenants and slow consumers
across multiple rate windows. Record p50/p95/p99 time to first data, tokens per second, peak
RSS, CPU, writer queue depth and settlement error. Test ledger storage failure, abrupt process
loss and backup restoration, and set acceptance thresholds from your SLO.

## Catalog prices

The bundled catalog is a starting point. The GPT-5.4 mini fixture uses
[standard pricing](https://developers.openai.com/api/docs/models/gpt-5.4-mini) of $0.75 input,
$0.075 cached input and $4.50 output per million tokens. Built-in entries model long-context
tiers, cache-write TTLs, speed, service-tier and geography multipliers and server-tool fees as
published on 13 December 2026, with the announced changes on their dates (Gemini 3.6 and 3.8
Flash doubling on 1 January 2027 and Gemini 4 cache writes at 1.25x the input rate from 12
January 2027, both taken as midnight UTC) and DeepSeek's off-peak half price by UTC hour (Chinese
public holidays, also off-peak, are estimated at the peak rate). Budget holds use the dearest of
the current and announced prices. Negotiated prices require operator validation.
A test fails once a current entry is more than 120 days older than `CATALOG_REVIEWED`.
Signatures authenticate catalog contents, and `verify_catalog_update` refuses a signed snapshot
older than the loaded one. There is no invoice reconciliation.

## Limitations

Gateway rate and spend enforcement is process-local; there is no distributed budget
coordinator. The HTTP surface excludes batch administration, realtime sessions, media
generation and runtime lifecycle control.
