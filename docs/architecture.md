# ConnectLLM Architecture

The runtime spans five layered workspace crates covering contract types, the execution engine, a facade for
applications, the HTTP gateway and the CLI. The separate provider kit and conformance crates support [external adapters](provider-development.md). Runtime crates do not depend on them.

## Crate Dependency Graph

```text
  connectllm-cli (binary: connectllm)
       │
       ├──────────────────────────┐
       ▼                          ▼
  connectllm-gateway       connectllm (SDK facade + prelude)
       │                          │
       └──────────────┬───────────┘
                      ▼
               connectllm-engine (Client, interceptors, rustls transport, adapters, catalog, routing)
                      │
                      ▼
               connectllm-core (IR types, LlmError, TrustedHostPolicy, traits)
```

### Layering Rules

- **`connectllm-core`** requires no running async runtime, HTTP client, TLS stack or database.
  Its direct dependencies are `base64`, `bytes`, `futures-core`, `http`, `serde`, `serde_json`,
  `thiserror`, `tokio-util` and `zeroize`. Cancellation uses `tokio-util`, which pulls in Tokio.
- **`connectllm-engine`** owns HTTP execution (`reqwest` + `rustls`), cloud auth, the wire codecs,
  the interceptor chain and routing. It never depends on `axum`, `rusqlite` or `clap`. Providers
  and heavy subsystems are cargo features (see the README); the facade forwards the same features.
- **`connectllm-gateway`** and **`connectllm-cli`** wrap `connectllm_engine::Client` with the
  server, virtual keys, the audit ledger, Prometheus metrics and OTLP export. Both enable every
  provider.

Every crate uses edition 2024, MSRV 1.89, and forbids `unsafe` code.

---

## Intermediate Representation

- **`ChatRequest` / `ChatResponse`** keep ordered `Message` blocks (`Text`, `Reasoning`, `ToolUse`,
  `ToolResult`, `Media`, `Compaction`), explicit `CacheControl` breakpoints with TTLs,
  `ResponseFormat::JsonSchema` and `ReasoningConfig`.
- **Reasoning round-trips**: `ReasoningBlock` keeps visible text and summaries plus the provider's
  opaque reasoning state (`OpaqueToken`, with the item id where the provider needs one). OpenAI
  encrypted reasoning, Anthropic signatures and redacted thinking, and Gemini thought signatures are
  replayed on the next turn. In a stream, `ReasoningStart` names a reasoning block's item id as the
  block opens (OpenAI Responses), before its deltas and its closing `ReasoningSignature`.
  `ReasoningBlock::summary` holds one string per summary part, and adapters replay the parts as
  they came; `summary_text()` joins them for display. A stream's `ReasoningDelta` names the part
  each summary delta extends in `summary_index`.
- **Streaming**: every stream ends with exactly one `MessageEnd` or one error. A stream cut off
  before its terminal event ends with a transient error, never with a made-up `Stop`.
  `StreamAccumulator` folds events into a `ChatResponse`; `try_finish` rejects tool calls whose
  arguments are not valid JSON.
- **Usage**: `input_tokens` is total input,
  `uncached_input + cached_input_tokens + cache_write_tokens`, and `output_tokens` is total output,
  `visible_output + reasoning_tokens`. Cache writes are split into 5-minute, 1-hour, 30-minute and
  12-hour TTLs where the provider reports them, and each is priced separately. Usage also records
  billable server-tool calls and the speed, service tier, inference geography and background
  completion window the call ran in,
  and `iterations`: each separately billed sampling step (an Anthropic compaction pass, a declined
  model's attempt and the fallback that answered) with its model. When the iterations cover the
  top-level counts, cost is the sum of the iterations, each at its model's rates.
- **Context management**: `ChatRequest::context_edits` (`ContextEdit`: compaction at a threshold,
  tool-result and thinking clearing, or a provider's own edit), `compaction` (a summary in place of
  a reply) and `refusal_fallbacks` (models the provider retries on after a policy refusal) are
  Anthropic features; other adapters drop them under `WarnAndDrop` or fail. `ResponseMeta` reports
  `served_by_fallback` and `applied_context_edits`, and `FinishReason::Compaction` a turn that
  stopped after its summary.
- **Background responses**: `ChatRequest::background` marks a request to run on the provider
  after the call returns (OpenAI Responses and Gemini Interactions `background: true`), with a
  completion window and continuation id (OpenAI only). `BackgroundModel` submits, retrieves, cancels and resumes such responses;
  `BackgroundResponse` reports the state (`queued` through `completed`, `incomplete`, `failed`
  or `cancelled`) and, once stopped, the answer as a `ChatResponse`; `BackgroundEvent` pairs a
  stream event with the provider's `sequence_number` for resuming.
- **Pricing**: `ModelPricing` has a nested long-context tier (a call over the threshold is priced
  entirely at the tier, as for OpenAI's 272K and Claude Haiku 5.5's 100K tiers), token-cost
  multipliers keyed `speed:<v>`, `tier:<v>`, `geo:<v>` and `window:<v>`, multipliers for set UTC
  hours of the week (`time_windows`, such as an off-peak discount), per-call server-tool fees,
  and announced price changes (`scheduled`: each a complete pricing from its `effective_from`
  time). A call is priced at the rates in effect when it is priced, which is when it ends.
  Budget reservations use `ModelPricing::upper_bound`: the dearest input-side rate, any tier the
  input estimate could reach (at twice the estimate), the multipliers the request asks for
  (except a background completion window's discount, which applies only once the usage reports
  it) and any time-window surcharge, over the current and every later scheduled pricing. Costs are
  fixed-point microdollars (`$1.00 = 1_000_000`) with saturating arithmetic, rounded up once.

---

## Execution Pipeline and Error Dispositions

The chat chain runs cancellation, custom interceptors in insertion order, budget, concurrency,
VCR, retry and routing. Built-in kinds have fixed positions. Adding one again replaces it.
Custom middleware now runs before pricing so admission sees the transformed request. The
default builder installs cancellation, an uncapped budget guard and chat retries. VCR needs
the `vcr` feature and an explicit interceptor.

Other operations have [dedicated guards](support.md). `CallContext::with_deadline` bounds
queueing, dispatch, backoff and stream consumption. An expired deadline returns
`LlmError::Cancelled`. Use `with_retries(false)` for a single chat attempt. This also
suppresses chat failover. Transport credential refresh remains independent.

`ErrorDisposition` tells the pipeline what to do with an error:
- `RetryAfter(Option<Duration>)`: retry, honouring the provider's hint (`Retry-After`,
  `retry-after-ms`, Gemini `RetryInfo`), capped at one hour. A hint longer than the retry policy's
  maximum backoff returns the error instead.
- `RefreshAuthAndRetry`: the transport refreshes credentials once on a 401; the retry interceptor
  does not retry it again.
- `FailoverAllowed`: try the next endpoint in the route (local resource exhaustion, model not
  found).
- `DeadLetterRow`: a deterministic per-row failure (context overflow, content filter).
- `HaltPipeline` / `Cancelled`: stop.

Retries and failover share one attempt budget, cool-downs are kept per endpoint and model, and
nothing is retried after stream frames have reached the caller.

---

## Routing

A strategy such as `route:fastest`, `route:cheapest`, `route:local-first`, `route:zdr` or
`route:cache-sticky` needs a concrete SDK fallback chain. A suffix such as `:nitro`, `:floor`,
`:local` or `:zdr` retains the base model. Placement constraints also apply to chain members.
Automatic chat selection checks model membership using cached discovery or catalog support.
Explicit SDK chains are operator assertions about model availability. Check custom endpoints
without discovery yourself.

[Routing examples](adoption.md) cover cost forecasts, first-token and completion objectives
and `Client::explain_chat`. Cache affinity uses rendezvous hashing over endpoint and model,
preserving the order of surviving targets when one leaves. Changing from the previous modulo
algorithm can move existing conversations once. Local readiness includes the explicit output
allowance in the estimated window requirement.

Discovery uses up to eight concurrent lookups and a default ten-second cache. Fastest routing
periodically probes eligible unmeasured routes (every 32nd selection on the tracker). The
tracker bounds route history to 4,096 entries and expires stale samples after 15 minutes.

---

## Embedded SDK vs Gateway

- **Embedded SDK (`connectllm`)**: no extra network hop; the application holds credentials in
  process through `AuthSigner` implementations.
- **Gateway (`connectllm-gateway`)**: central virtual keys, budgets, PII policy and audit, and
  cross-dialect compatibility (for example, Anthropic clients talking to OpenAI, Bedrock or Ollama
  backends), with pass-through when the client's dialect matches the backend's. See
  [gateway.md](gateway.md).
