# Durable chat accounting

Use `ClientBuilder::with_attempt_sink` for unary and streaming chat. Give each logical call
a unique, nonsecret `CallContext::with_request_id`. The SDK generates a random 128-bit
attempt ID for each candidate it tries. Automatic retries, failover and HTTP credential
refresh resends each get a new ID. The ID stays in the ledger and is not an upstream
idempotency key. The SDK cannot deduplicate work accepted by a provider.

The [SQLite example](../crates/connectllm/examples/attempt_ledger.rs) shows a bounded worker,
a shared ceiling, an atomic reservation and revision-checked replacement. Run the offline
restart test with `cargo test -p connectllm --example attempt_ledger`.

## Compatibility

The workspace uses Rust 1.89, edition 2024, and exact matching versions of
`connectllm-core`, `connectllm-engine` and `connectllm` (0.3.0). The facade re-exports
records in `connectllm::core` and the channel in `connectllm::engine::accounting`.
Accounting requires no additional feature. SQLite is an example dependency only.

| Facade and engine features | Chat support |
| --- | --- |
| No defaults | Custom adapters |
| Defaults | OpenAI, Anthropic, Gemini and local endpoints |
| `bedrock` | Bedrock Converse and streaming, enables `aws-auth` |
| `vertex` | Vertex AI and streaming, enables `gemini` and `gcp-auth` |
| `bedrock,vertex` | Both cloud adapters together with or without defaults |
| `vcr` | Zero-charge replay receipts |

## Admission and delivery

1. Start a worker reading `AttemptSink::channel(capacity, timeout)` before running calls.
   Each outstanding attempt occupies one reserved receipt slot. Admission needs another
   queue slot until the worker reads it. Size the queue for concurrency and bursts.
   A closed or saturated queue fails closed. If no receipt slot is available, no attempt
   starts and there is no event. No unbounded retry queue or disk spool exists.
2. Routing and any discovery run first. The budget guard reserves for the selected
   endpoint and model inside the retry loop. It uses estimated input at the highest
   applicable input or cache rate and requested maximum output, falling back to the
   catalog maximum or 4,096 tokens. A request that may run a model more than once in one
   call is held for each run: one more for a compaction edit (the summary pass) and one
   per refusal fallback (one for the provider's default), each at the dearest of the
   requested model and the named fallback models the catalog prices. Actual charges can
   exceed this estimate.
   `remaining_microdollars` is the per-call cap before the proposed hold. The guard
   also checks the shared global cap. Local rejection produces a receipt without an
   admission event. Unknown prices have no upper amount and fail under a cap.
3. For `AttemptEvent::Admit`, commit the quote as revision zero under its attempt ID
   before sending `true` through the reply channel. Check all durable limits in the same
   transaction. Replying `false` returns a quota error. A lost reply or timeout returns
   an invalid-request error. Process events in order so a late commit cannot resurrect a
   released hold. Recheck cancellation before dispatch. When a caller drops the future
   during admission, a never-dispatched receipt follows the proposal.
4. The engine sends revision one into the reserved slot without awaiting storage.
   Keep the worker alive through shutdown and drain it after dropping clients and streams.
   Delivery is in-memory. A worker failure or process crash can leave a hold without a
   terminal receipt. Receipt fields contain IDs, pricing, outcomes and usage only. Use
   nonsecret endpoint and model IDs. No prompt, output, headers or error bodies are copied.

The boundary for custom models is invocation of the adapter. Private retries inside
third-party models are invisible. Built-in adapters (OpenAI, Anthropic, Gemini, Vertex and
Bedrock) send every provider request through the built-in HTTP transport, so their
boundary is the send: an encoding, validation or signing error before it is
`NeverDispatched`. The transport records response request IDs as soon as headers arrive.
Credential requests a signer makes while signing (Google OAuth and metadata, Entra and
managed identity, AWS STS, SSO and instance metadata) run outside the attempt: they never
finish it, admit another one or set its request ID. This API excludes discovery, raw HTTP,
embeddings, reranking, batch and token counting; background responses are covered as described
below. Middleware that bypasses routing also
bypasses admission. VCR hits emit a replay receipt at cassette selection with zero retained
cost and no admission, including stream cassettes that end without `MessageEnd`; those
take their route from `MessageStart` and usage from the last `UsageUpdate`. Recorded usage
is historical.

Retries still require `allow_retries` and a retryable error. Opting in allows retry or
failover even with usage in error provenance before the first event. Once an event has
been exposed, the SDK never restarts the stream. Dropping the setup future or stream
finalizes the attempt with the latest observed cumulative usage. An idle returned
stream has a cancellation and deadline watcher. The watcher does not drain upstream.
A completed receipt wins over later cancellation. Cancellation cannot retract a send.

## Background responses

`Client::submit_background` and `submit_background_stream` admit one attempt per submission,
quoted like a chat attempt on the chosen endpoint (the undiscounted price, even for a `2h` or
`8h` window). The attempt does not end when the call returns: it stays open, holding its
reservation and its receipt slot, until the client sees the response stop. Size the channel for
the background responses you keep open as well as for concurrent calls. The submitting call's
cancellation and deadline no longer apply once it has returned.

- The first `retrieve_background` or `cancel_background` that returns a stopped response, or a
  submitted or resumed stream reaching `MessageEnd`, sends the receipt: `Success` for a
  completed or incomplete response, `Failed` or `Cancelled` otherwise, with the provider's usage.
  A discounted window is recorded in `usage.completion_window` when the provider reports the
  Standard tier, so the estimate applies the window's price. Polls of a running response, and
  repeated retrievals of a settled one, send nothing.
- A stream that is cut off settles nothing, since the response keeps running; resume or
  retrieve it.
- A response the client never sees stop keeps its hold. When the last clone of the client is
  dropped, its attempt ends `Dropped` with an `Unknown` measurement and retains the quote, as
  any abandoned attempt does. Retrieval and cancellation requests run outside any attempt, so
  a response submitted before a restart can still be retrieved; reconcile its receipt from the
  usage it reports.

Without an attempt sink, the budget guard holds the same quote from submission and settles it
at the response's cost when the client sees it stop: the reported usage, or nothing for a
failed or cancelled response that reports none, as for a failed chat call.

## Reconciliation

| Measurement | Durable action |
| --- | --- |
| NeverDispatched | Release the hold. This includes rejected attempts and replay. |
| NotBilled | Release the hold. The provider refused the request with a status it does not bill. |
| Unknown | Keep the unresolved hold. No reliable usage was observed. |
| Partial | Keep the evidence and reconcile incomplete counts or an interrupted response. |
| Estimated | Store a provisional amount pending external confirmation. |
| Confirmed | Settle the provider amount or zero for a free endpoint. |

Use `usage.reported`, `missing_input` and `missing_output` to distinguish explicit
zeroes from omissions. Reasoning is part of output. Receipts preserve billable server tool
counts. Cache reads and writes across all supported lifetimes
are part of input. `usage.iterations` lists each sampling step a provider billed
separately (Anthropic compaction passes and the attempts of a refusal fallback chain);
the top-level counts cover only the answering step, so the estimate prices each
iteration at the catalog rates of the model it names. The receipt separates the last adapter-reported cost from the
SDK estimate. A catalog price alone cannot confirm a bill, including the cost a client
reports when it is itself registered as another client's chat adapter. For successful
attempts the guard settles to the final price or an estimate.

A built-in adapter's attempt is `NotBilled` and retains zero when every response it
received had a status providers do not bill and no usage came back: any 4xx except 408
and 499, plus 503 and 529. These are refusals before inference (bad request,
authentication, permission, not found, payload or context limits, rate limits, overload).
A 401 that triggers a credential refresh is one such attempt, so the resend is admitted
against the full per-call cap. 408 (the provider timed out reading the request) and 499 (a
proxy saw the client close) can follow work that started, and 500, 502 and 504 can follow
a billed generation, so those keep the hold. For every other failed or abandoned priced
attempt (transport errors, timeouts, failures mid-body, and any custom adapter, whose
traffic the transport cannot see in full) the guard retains at least the quote and any
higher observed or estimated cost. Use the caller store to enforce stricter holds until
verification.

After restart, query revision-zero rows and unresolved receipts before admitting more
work. Never infer a refund from elapsed time. Without provider evidence leave the
outcome unresolved. If external billing evidence arrives, use `receipt.confirmed(cost)`
on the latest snapshot, or construct a confirmed receipt from a surviving quote.
Serialize reconciliation per attempt. Replace only on a strictly higher revision.
Sum the current rows or apply the difference in the same transaction. The SDK has
no automatic provider lookup. Corrections affect the caller's ledger only. The
process-local budget guard is conservative and resets with a new client and fresh guard.
