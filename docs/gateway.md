# Gateway Deployment & Operations

`connectllm-gateway` is an HTTP/SSE server that speaks the OpenAI, Anthropic and Gemini APIs in
front of your configured local and cloud endpoints. `connectllm serve --config <file>` runs it;
[`connectllm.example.toml`](../connectllm.example.toml) documents every key.

## HTTP Routes

| Route | Method | Description |
| :--- | :--- | :--- |
| `/v1/responses` | `POST` | OpenAI Responses (unary JSON and SSE) |
| `/v1/responses/input_tokens` | `POST` | OpenAI Responses input token count |
| `/v1/responses/{id}` | `GET` | Retrieve (or with `stream=true`, resume) a background response the caller's key submitted |
| `/v1/responses/{id}/cancel` | `POST` | Cancel a background response the caller's key submitted |
| `/v1/chat/completions` | `POST` | OpenAI Chat Completions (unary JSON and SSE) |
| `/v1/messages` | `POST` | Anthropic Messages (unary JSON and SSE) |
| `/v1/messages/count_tokens` | `POST` | Anthropic token count |
| `/v1beta/models/{model}:{action}` | `POST` | Gemini `generateContent`, `streamGenerateContent`, `countTokens` and `embedContent`; any other action is 404 |
| `/v1/embeddings` | `POST` | OpenAI-format embeddings |
| `/v1/rerank` | `POST` | Rerank (Cohere, Voyage, Jina, vLLM and TEI backends) |
| `/v1/models` | `GET` | Catalog and endpoint model listing; `?live=true` refreshes upstream listings. Needs a key when keys are configured |
| `/metrics` | `GET` | Prometheus text format `0.0.4`. Needs an admin key or the metrics token when keys are configured |
| `/v1/admin/ledger` | `GET` | Ledger verification and spend summary. Needs an admin key |
| `/healthz` | `GET` | Liveness probe. Exempt from the request limit and the keyless guard |
| `/readyz` | `GET` | Readiness requires a registered endpoint, an enabled key if auth is required, and available ledger capacity. Does not contact providers |

Token-count routes are authenticated, rate-limited (RPM) and audited, but never billed.

---

## Authentication and Keyless Mode

With `[[virtual_keys]]` configured, every route except `/healthz` and `/readyz` requires a key, whatever
`require_auth` says. Keys arrive as `Authorization: Bearer …`, `x-api-key` or `x-goog-api-key`.
The gateway checks the key from the headers before it reads the request body, so an
unauthenticated request gets 401 without its body being read.

`connectllm keygen --id app-prod` prints a new 256-bit key and the `[[virtual_keys]]` block with
its SHA-256 hash. The gateway stores only the hash and looks a presented key up by hash; with
random 256-bit keys, neither a salt nor a constant-time comparison adds protection.

Without keys the gateway runs in keyless mode, which is meant for a single developer machine:
- it refuses to start on a non-loopback bind address;
- it answers only requests whose `Host` is loopback (or absent), which blocks DNS rebinding;
- `POST` requests must be `Content-Type: application/json` (otherwise 415), which blocks
  cross-site form posts from a browser.

Each `[[virtual_keys]]` block can set:
- `allowed_endpoints` and `allowed_models` allowlists;
- `rpm_limit` and `tpm_limit` (sliding one-minute windows);
- `max_concurrent`, the metered calls the key may have in flight at once (streams count until
  they end), on top of the gateway-wide `max_concurrent_requests`;
- `max_budget_microdollars`, a lifetime limit for estimate-based admission;
- `require_zdr` and `require_local`;
- `is_admin` (ledger and metrics access) and `disabled`.

---

## Choosing a chat route

Use a real model ID. With no endpoint pin, the gateway applies virtual key and placement
constraints, checks discovered model membership and ranks candidates local-first by default.
A model suffix such as `:ttft`, `:completion`, `:estimate` or `:sticky` changes the ranking.
The gateway strips the suffix before dispatch and needs translation to do so. The
`x-connectllm-endpoint` header takes precedence over `default_endpoint`. Both pin the
destination and keep placement constraints in force. Bare `route:*` strategies need an SDK
chain mapping them to real models. See [routing examples and tradeoffs](adoption.md#five-minute-rust-path).

## Budgets and Metering

Admission checks settled spend plus outstanding reservations for the key. A request whose
estimate would exceed the budget gets 429 with `x-should-retry: false` and no `Retry-After`
(see [Error responses](#error-responses)). **Final spend can exceed this limit.** Tokenization,
media, provider-managed context and tools, pricing tiers and uncertain retry outcomes can differ
from the quote. Set an independent provider limit when a deployment needs a guaranteed ceiling.

- The chat estimate uses roughly one token per four text bytes, rounded up, plus 1,600 per
  media block. Output uses the request limit, then the catalog limit, then 8,192.
- The reservation applies the catalog multipliers for the speed, service tier and inference
  geography the request asks for (on pass-through too). Settlement prices the mode the
  provider reports in its usage.
- A capped key needs a catalog rate for a billable model or an explicit `fallback_pricing`.
  Otherwise admission returns 403. Provider-qualified catalog listings keep distinct prices.
  A local zero-price catalog placeholder supplies no rate for a paid deployment, even when
  resolved by alias. Check the deployment's rates and units before enabling billing.
- Each calculated cost rounds **up** to whole microdollars after summing the token categories.
  This can overstate small charges relative to a provider invoice. An explicit zero is retained.
  If counts are unavailable, metering uses estimates where possible, including embeddings and
  partial streams. The ledger and traces identify the usage source.
- TPM reserves the input estimate plus the maximum output, capped at `tpm_limit`, and corrects
  the sliding window to the actual usage on settlement. A request whose input estimate alone
  exceeds `tpm_limit` can never be admitted and gets 400. RPM, TPM and `max_concurrent`
  rejections are 429 with `Retry-After` set to the seconds until the window can admit the
  request.
- The ledger supplies verified balances, including unresolved estimates. One gateway process
  writes a ledger at a time (see [Audit Ledger](#audit-ledger)). Rate windows are in memory
  and restart empty.
- Set `billable` independently of locality. Unset defaults to free for local endpoints and
  paid for remote endpoints. The configured retention policy is separate.
- Missing input and output quantities are estimated independently. Reported zero counts
  remain zero on a completed call. A malformed successful embedding can still carry reported
  spend. A rejected upstream call incurs no generation charge. A transport error with no
  response can leave the provider outcome unknown, so the gateway estimates prompt spend.
- Failed and abandoned calls are audited. A client disconnect, or a client that stops reading
  for `response_write_timeout_secs`, is recorded as 499. A call cancelled at shutdown is
  recorded as 503.

---

## Error responses

Gateway errors use the error shape of the route's API, so the official SDKs raise their usual
typed errors:

| Routes | Body |
| :--- | :--- |
| OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, …) | `{"error": {"message", "type", "param", "code"}}` |
| Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) | `{"type": "error", "error": {"type", "message"}}`, with Anthropic's types (`invalid_request_error`, `authentication_error`, `permission_error`, `not_found_error`, `request_too_large`, `rate_limit_error`, `api_error`, `overloaded_error`, `timeout_error`) |
| Gemini (`/v1beta/…`) | `{"error": {"code", "message", "status"}}`, with `google.rpc` status names and a `RetryInfo` detail when a retry delay applies |

Stream errors after the response has started are sent as an SSE `error` event with the same
body. The OpenAI `code` is a stable identifier such as `invalid_api_key`,
`rate_limit_exceeded`, `insufficient_quota`, `upstream_auth_failed` or `gateway_shutting_down`;
traces report it as `error.type`.

| Condition | Status | Headers |
| :--- | :--- | :--- |
| Unknown or missing virtual key | 401 | |
| RPM, TPM or `max_concurrent` limit reached | 429 | `Retry-After` (seconds until the window frees) |
| Input estimate alone over `tpm_limit` | 400 | |
| Budget exhausted | 429 | `x-should-retry: false`, no `Retry-After` |
| Upstream rejected the gateway's own provider credentials | 502 | `x-should-retry: false` |
| Upstream rate limit / quota | 429 | `Retry-After` from the provider (else 1) / `x-should-retry: false` |
| Gateway at `max_concurrent_requests`, ledger queue full, or shutting down | 503 | `Retry-After: 1` |

Budget exhaustion keeps OpenAI's `insufficient_quota` 429 convention (Anthropic answers an
exhausted spend cap with a 429 that carries no `retry-after` too), so existing quota handling
keeps working. The official OpenAI and Anthropic SDKs honour `x-should-retry: false` and stop
retrying at once instead of retrying a request that cannot succeed until the budget is raised.
An upstream credential failure is a 502, not a 401, so clients do not blame or rotate their
gateway key.

---

## Same-Dialect Pass-Through

With `enable_passthrough = true` (the default), native chat requires one eligible raw
endpoint with a matching dialect and no model rewrite. The response includes
`x-connectllm-passthrough: true`. If these conditions fail, the gateway translates through
the shared message format. Set `require_native_chat = true` to reject such requests.
Keys, PII policy, budget and metering apply on both paths.

- A successful HTTP status may precede a failed generation. The gateway records a missing
  terminal event, malformed frames, idle timeout or provider error as a failed stream.
  It cannot change a status already sent to the caller, so it ends the stream with the same
  frames a translated stream gets: for Responses an `error` event and `response.failed` that
  continue the upstream's `sequence_number`s and carry its response id and items, for the
  other APIs an `error` event in their error shape. A stream that closes before its terminal
  event ends this way too.
- A request holding a reasoning envelope (see Reasoning signatures) is translated rather than
  passed through, so the envelope is unwrapped before the provider sees it.
- OpenAI Chat streams are forced to `stream_options.include_usage = true` so they can be billed;
  the forwarded body may have its keys re-ordered. When the client did not set
  `include_usage = true`, the final usage-only chunk (empty `choices`) is metered and not
  relayed.
- `anthropic-beta` is forwarded to the upstream exactly as the client sent it. A beta is never
  dropped while the body field it unlocks stays: the provider would then fail the request or
  ignore the field, which is what the provider's guidance for proxies warns against. Native
  requests with `context_management` (`clear_tool_uses_20250919`, `clear_thinking_20251015`,
  `compact_20260112`), refusal fallbacks, `thinking.block_binding` or a system message's
  `clear_at` therefore work with the betas their SDK sends, and the response's
  `context_management` fields come back unchanged. The one exception is a beta whose cost the
  ledger cannot see: the code execution (`code-execution-*`) and skills (`skills-*`) betas are
  billed by container time, which a response does not report. A request that names one is
  refused with a 400 that names it, unless that exact value is listed in
  `anthropic_beta_allowlist`; listing it means the operator accepts the cost risk. The refusal
  list is a small constant in the gateway code. Fast mode, 1M context, cache TTLs, compaction,
  refusal fallbacks and betas this version does not know are forwarded as sent. Fast mode is
  priced from the speed the response reports in `usage.speed` (the hold uses the request's
  `speed`), so a response that reports `fast` is billed at the fast rate.
  Translated requests get their betas from the adapter. Metering prices each entry of
  `usage.iterations` (compaction passes, declined and fallback attempts) at its own model's
  rates. Pass-through relays the body and the response unchanged, so thinking blocks with
  empty text, `block_binding` and `input_transformations` reach their destination as sent. A
  translated Anthropic request keeps `role: "system"` messages in place for an Anthropic
  upstream, maps `block_binding` and `clear_at`, reads `tool_addition` and `tool_removal`
  blocks and `defer_loading` (an upstream that is not Anthropic gets them folded into its
  tool list, with a warning), and returns `input_transformations` on the
  message, or on the final `message_delta` of a stream (the stream's `message_start` goes out
  before the upstream answers).
- The gateway's own span continues the caller's W3C `traceparent`; the caller's header is not
  copied upstream.
- A non-JSON 2xx upstream body returns 502 and is billed at the estimate.

---

## Dialect Translation

Without pass-through, the gateway translates each request into the engine's shared message
format and renders the result in the route's API. Translation is lossless or refused: input
the shared format cannot carry is a 400 (`invalid_request_error`), never silently dropped.

**Requests.**
- Unknown content part types, roles and `tool_choice` values, and invalid base64 in images,
  audio or files, are 400s.
- Tool results keep arrays of parts: Chat `tool` messages, Responses `function_call_output`
  (`input_text`, `input_image`, `input_file`) and Anthropic `tool_result` (text, image and
  document blocks).
- Server tools are not turned into client functions. Web search, web fetch, code execution,
  file search and URL context become portable built-in tools that any provider supporting them
  receives; other server tools (Anthropic `tool_search`, Responses `image_generation`, Gemini
  tool groups) are forwarded verbatim only to an upstream of the same API, and dropped with a
  warning (or refused in strict mode) elsewhere.
- Provider items in history that the shared format does not model (Anthropic
  `server_tool_use` and its results, Responses `web_search_call`, Gemini `executableCode`)
  are kept as opaque blocks and replayed only to an upstream of the same API.
- Requests that name state stored on the upstream (Responses `item_reference` and
  `conversation`, Gemini `cachedContent`) are 400s unless they are passed through natively.
- Responses `background: true` is served only by native pass-through to an OpenAI Responses
  endpoint (protocol `open_responses`). On any other route
  (translated, a different upstream API, pass-through off, a model rewrite) it is a 400 that
  says so, before anything is sent. Because the provider keeps a background response's data
  while it runs, a route that requires zero data retention, or an endpoint declared `zdr`,
  refuses it with a 403. The gateway records the key, endpoint and model of each background
  response it submits in the ledger database, and forwards these to that endpoint with the
  upstream's own credentials: `GET /v1/responses/{id}` (retrieve; `stream=true` with
  `starting_after=N` resumes the event stream; `include` and `include_obfuscation` pass), and
  `POST /v1/responses/{id}/cancel`. Another key gets 404 for the id, and so does any id the
  gateway did not submit or no longer keeps. The records survive a restart, so a response still
  running at the provider can be fetched, cancelled and billed after one. Apart from records protected by outstanding holds, the ledger keeps the
  newest 10,000 records and none older than 30 days (OpenAI's default for a stored response);
  the oldest are dropped as new ones are added. A gateway on an in-memory ledger (an embedder's
  `AuditLedger::open_in_memory`) keeps them only while it runs. Other query parameters are 400s.
  Billing: each record keeps what the ledger has billed for its response so far (input,
  output, cached and reasoning tokens, and microdollars). The queued reply has no usage, so a
  unary submission is billed at the input estimate. A streamed submission is billed when the
  stream ends: the final usage if the stream showed it, otherwise (the stream closed early or
  the client left) an estimate from the input and the output seen. The first retrieve, cancel
  or resumed stream that shows the response stopped carries the provider's final usage.
  The gateway waits for settlement before returning that response or relaying its terminal
  event. If the write fails, the gateway returns an error or interrupts the open stream.
  Retrieve the response again after the ledger recovers. Every
  one of these events bills only what the record does not hold yet, per amount and never below
  zero, and updates the record (and marks it settled, for the final usage) in the same
  transaction. So the usage is billed once whichever connection reports it first, two
  follow-ups at once bill it once, and a restart or crash between any two of them changes
  nothing. The record also names the submitting stream's request, so if the gateway stops
  before that stream's event is written, reconciling its hold offline counts toward the
  response in the same way. Once a response is settled nothing more is billed: a follow-up writes no event, and
  the submitting stream, if it ends later, writes a zero event (which still releases its
  budget hold). An estimate is topped up to the final usage but never lowered, so where it was
  higher it stands. Budgets count what the ledger billed. A unary submission's record is
  written in the transaction that bills the submission; a streamed one's as soon as the stream
  shows the response id, before the client sees it. A response never fetched again retains the submission charge and any
  [remaining budget hold](#background-reservations-and-invoice-comparison). Completion windows (`background_options`) pass through, but the provider's
  discount for `2h` and `8h` is not applied to the gateway's price. Retrievals count against
  the concurrency limits, not a key's request or token rates.
- Mapped request fields include `store`, `service_tier`, `parallel_tool_calls`,
  `safety_identifier` (or `user`), Chat `verbosity` and Responses `text.verbosity`,
  `prompt_cache_key` and `prompt_cache_options`; Anthropic `speed`, `inference_geo`,
  `service_tier`, `metadata.user_id` and `thinking.display`; Gemini `thinkingLevel`,
  `thinkingBudget`, `includeThoughts` and `serviceTier`.
- Anthropic `context_management.edits` (`clear_tool_uses_20250919`, `clear_thinking_20251015`,
  `compact_20260112`; other types and options are kept verbatim), on-demand `compaction` and
  `fallbacks` are carried to an Anthropic upstream. No other API can express them: an upstream
  of another API fails such a request with 501 `unsupported_capability` in the caller's error
  shape before anything is sent.
- Gemini calls without ids get unique ids by position, and `functionResponse` parts without
  ids answer the previous turn's calls of that name in order. `ANY` with several
  `allowedFunctionNames` restricts the tool list to those functions. `fileData` becomes a URL
  with its MIME type.

**Reasoning signatures.** Signed reasoning state (Anthropic thinking `signature` and
`redacted_thinking.data`, Bedrock's equivalents, Responses `encrypted_content` and reasoning
item ids, Gemini `thoughtSignature`) reaches a client of the API that issued it unchanged. A
client of another API receives it in a reversible envelope in its own API's field (Anthropic
`signature` or `redacted_thinking.data`, Responses `encrypted_content`, Gemini
`thoughtSignature`; Chat Completions has no such field and gets the text only). The envelope
is standard base64 of `connectllm.reasoning.v1:` followed by JSON naming the provider, whether
the block was redacted, the payload, any item id and, for Anthropic and Gemini clients, the
block's summary parts (their APIs show one text, so OpenAI's parts travel in the envelope); it
is accepted back in either base64 alphabet, with or without padding, since Gemini SDKs
re-encode `thoughtSignature` bytes. When the client sends the history back, the gateway
unwraps the envelope, so the provider that issued the state gets its original bytes, item id
and summary parts. Envelopes are not authenticated: one
that names a provider the request is not routed to is dropped like any signature the upstream
cannot replay (the block keeps its text; a redacted block is removed). Gemini signatures stay
on the part they were issued on: the `functionCall` or text part, not a separate thought part.

**Responses.** Unary and streamed renderings produce the same objects, so the SDKs' stream
accumulators rebuild the unary response:
- Responses streams send `response.created` and `response.in_progress`, numbered events
  (`sequence_number`), `output_item.added`/`done` with whole items, content part, text,
  function call argument and reasoning summary events (one summary part per upstream part,
  numbered by `summary_index`; `output_text.annotation.added` for a Responses upstream's
  annotations), and end with `response.completed`,
  `response.incomplete` (`max_output_tokens` or `content_filter`) or `response.failed`.
- Anthropic streams start with a full `message_start` message and a `ping`, number content
  blocks contiguously, and report `refusal` (with `stop_details`), `stop_sequence` (with
  the sequence that fired, when the upstream named it), `pause_turn` and `compaction`.
  Compaction and `fallback` blocks are sent whole in `content_block_start`;
  `context_management.applied_edits` and `usage.iterations` are on the message and on the
  final `message_delta`. Other APIs render the `compaction` stop as an ordinary stop. Thinking
  blocks always carry a `signature` (an envelope when another provider issued the reasoning,
  empty when no state came with it).
- A Responses reasoning item keeps one id from `output_item.added` to `output_item.done`: the
  upstream's `rs_` id when a Responses upstream names the item as it opens, else a generated
  one. (A Responses-compatible upstream that names the item only when it is done streams the
  generated id, while the unary response carries the upstream's.)
- Usage carries each API's cache fields: Anthropic `cache_creation_input_tokens` and
  `cache_creation` by TTL (writes of unknown TTL count as 5-minute), OpenAI
  `cached_tokens` and `cache_write_tokens`, Gemini `cachedContentTokenCount` and
  `thoughtsTokenCount`.
- Chat chunks carry `id`, `created` and `model`; the first chunk's delta has `content: null`,
  so a streamed reply with only tool calls accumulates to `content: null` as the unary reply
  has, and a reply with neither text nor tool calls sends one empty `content` delta.

During translation to Anthropic or Gemini, parallel tool calls are buffered until complete and
emitted in start order. The limit is 128 pending calls and 8 MiB of combined strings per
stream. Invalid sequences, limit violations, upstream errors, idle timeouts and shutdown end
the stream with the API's stream error (for Responses, an `error` event and
`response.failed`). Responses compaction items retain their encrypted content and item ID on
replay; they require a Responses target.

---

## PII Gating

`pii_policy` (`"disabled"`, `"pin_to_local_only"`, `"pin_to_local_or_zdr"` or `"block"`) is checked
before any request leaves the machine. It scans every content block, tool definitions and
arguments, MCP headers and extra parameters, for chat, embeddings and rerank. Detection covers
API-key prefixes, email addresses, US SSNs (with or without dashes) and card numbers that pass the
Luhn check. Treat detection as a heuristic. Binary media and opaque provider state need
separate controls. Model discovery filters both cached and refreshed rows by the calling key.
When mounting `build_router` directly, restrict keyless listeners to loopback, set connection
limits and arrange a drain and ledger flush on shutdown.

---

## Server Limits

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `max_body_bytes` | 8 MiB | Largest request body |
| `body_read_timeout_secs` | 30 | Time to receive the body after the headers |
| `header_read_timeout_secs` | 15 | Time to receive request headers (also the idle keep-alive limit) |
| `request_timeout_secs` | 300 | Time to the response head; for a stream, to the first byte (504 after) |
| `max_concurrent_requests` | 256 | In-flight requests; a stream counts until it ends; excess gets 503 with `Retry-After` |
| `max_connections` | 1024 | Open client connections |
| `response_write_timeout_secs` | 120 | Time a response write may wait on a client that is not reading; the connection is then closed and the stream settled as 499 |
| `shutdown_drain_secs` | `request_timeout_secs` | Time in-flight requests get to finish after shutdown starts, before they are cancelled and settled |

Per-key `max_concurrent` (see [Authentication](#authentication-and-keyless-mode)) keeps one
tenant from holding every request slot.

Raw body buffers share a 128 MiB admission limit. Requests of unknown length reserve the
configured maximum. Decoded JSON, provider responses and other allocations need extra memory.
Raw streams also apply `request_timeout_secs` between upstream chunks.

The HTTP/1.1 server stops accepting traffic on Ctrl-C or Unix SIGTERM and gives in-flight
requests `shutdown_drain_secs` to finish. It then cancels what is still running: streams end
with an error event, and each call is settled in the ledger with the usage seen so far
(status 503; streams bill the input and the output already relayed, unary calls bill the
input estimate, because the provider may have started work). Connections that have not closed
5 seconds later are dropped, which settles their calls the same way. Then the ledger is
flushed. Only a failed flush is an error, so a cancelled drain still exits 0. A crash before settlement leaves an uncertain reservation pending until reconciliation.
[Background work](#background-reservations-and-invoice-comparison) can also keep a reservation after a clean shutdown. Embedders that mount
`build_router` call `GatewayState::cancel_in_flight` before flushing the ledger.
The upstream proxy, CA, connect timeout (10 seconds) and request timeout (120 seconds) apply
to every endpoint. See [operation policies](support.md) for retry coverage.

---

## Audit Ledger

The ledger is SQLite (`ledger_path`) in WAL mode with `synchronous=FULL` and a single writer
thread. Startup verifies the full chain on that thread to initialize balances before serving.
Online full verification (`?verify=full`, `connectllm ledger verify`) and pending-spend
listings run on a second, read-only connection inside one read transaction, so they never
delay settlements. It stores token counts, costs, endpoints, models and status, never prompts,
completions or plaintext keys.

One process writes a ledger at a time. Opening it takes an exclusive lock on
`<ledger_path>.lock`, held while the gateway runs; a second gateway on the same ledger fails
to start with "ledger is in use by another process". The `connectllm ledger` commands open the
ledger read-only when a gateway holds the lock, so they work against a running gateway. Writes
that hit contention (`SQLITE_BUSY`) fail that one call with 503 and leave the ledger healthy;
tampering, a lost writer or a storage error stop further writes.

Each event is chained to the previous one with HMAC-SHA256, including its sequence number, and a
MAC'd head row records the latest event. `UPDATE` and `DELETE` are blocked by triggers. Editing,
deleting, re-ordering or truncating events is detected by anyone who holds the ledger key.

The same database keeps the background response records (`background_responses`, see
[Dialect Translation](#dialect-translation) above). They are not events: a record is updated
when an event bills its response and deleted when it ages out. Each row has its own MAC, so an edited record (another
owner, say) is detected and treated as tampering; deleting a record only ends access to that
response.

The key comes from, in order:
1. `CONNECTLLM_LEDGER_KEY` (hex, at least 32 bytes);
2. the file at `ledger_key_path`;
3. a key generated at `<ledger_path>.key` (mode 0600), with a warning.

A key stored next to the ledger protects against accidents, not against someone who can write to
that directory. Keep the key elsewhere (a secrets manager, another volume) if the ledger must
stand up to tampering. The gateway refuses to open a ledger with the wrong key or an unknown schema.

### Upgrading and recovering a ledger

1. Stop the writer before upgrading. Take a consistent SQLite backup including committed WAL
   data and separately preserve the matching key. Test on a copy first. Opening schema v2, v3
   or v4 read-write, even with a CLI ledger command, upgrades it to v5 (which adds the
   background response records) in a transaction; a
   read-only open refuses a ledger that needs the upgrade. Older event hashes remain
   verifiable. Rolling back requires the prior binary and its backup. Reconcile any
   subsequent spend before resuming traffic.
2. The CLI verifies the chain before serving. New events authenticate usage provenance.
   Capped calls persist a positive reservation before dispatch. The signed head covers the
   pending reservations through their count and the XOR of a keyed PRF of each one, which is
   never stored: without the key, rows cannot be added, removed or edited without the head
   failing to verify, and a write costs the same however many calls are outstanding. A final
   event retires its matching hold atomically. Cancellation while waiting for persistence
   queues a void after the insert, before any upstream dispatch.
3. After interruption, verify the ledger and review the summary. An unresolved hold continues
   to count against spend. With the writer stopped, match the pending key and request IDs
   to provider records. Once the outcome is known, record one verified settlement with those
   IDs via `AuditLedger::reconcile_pending` and verify again. A hold of a stream that
   submitted a background response is billed like that stream's own event: only what the
   response's record does not hold yet (nothing, if a retrieval already billed its final
   usage), and the record counts it, so a later retrieval bills only the rest. Never manually
   delete a hold. Keep uncertain calls reserved. The gateway does not automatically reconcile provider invoices.
4. Monitor `connectllm_ledger_queue_depth` and `connectllm_ledger_ready`. The 1,024
   writer slots cover queued work and capacity reserved for in-flight settlements. A capped
   request with a positive hold needs a second slot for the insert. Saturation rejects new
   work before dispatch. Write failures degrade readiness. Investigate storage, logs and pending
   reservations before restarting. A detached settlement can fail after a response was sent.

Externally anchor ledger snapshots and event heads. A valid older database with its own signed
head can be replayed. The event hash from `/v1/admin/ledger` alone cannot detect a rollback
that only changes pending reservations.

```sh
connectllm ledger verify --db .connectllm/ledger.db --key-file /run/secrets/ledger.key
connectllm ledger pending --db .connectllm/ledger.db --key-file /run/secrets/ledger.key
connectllm ledger summary --db .connectllm/ledger.db --key-file /run/secrets/ledger.key
```

`GET /v1/admin/ledger` verifies events added since the last check; `?verify=full` re-checks all.
If a ledger write fails, a unary request returns 500 (503 with `Retry-After` when the ledger is
only busy or its queue is full); for a stream the failure is logged.

---

## Observability

- **Prometheus**: `GET /metrics` exposes `connectllm_requests_total`,
  `connectllm_passthrough_total`, `connectllm_input_tokens_total`, `connectllm_output_tokens_total`,
  `connectllm_cached_input_tokens_total`, `connectllm_cost_microdollars_total`,
  `connectllm_latency_ms_sum` and `connectllm_latency_ms_count`. The model label is the catalog or
  allowlisted model id (at most 128 characters), otherwise `other`, so callers cannot inflate label
  cardinality. When keys are configured, scrape with an admin key or with the bearer token whose
  SHA-256 is `metrics_token_sha256`.
- **OTLP traces**: set `otlp_endpoint` (and `otlp_allowed_hosts` for a remote HTTPS collector) to
  export spans following the OpenTelemetry GenAI semantic conventions: span name
  `{operation} {model}`, `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`,
  `gen_ai.request.stream` (streams only), `gen_ai.response.model`, `gen_ai.response.id`,
  `gen_ai.response.finish_reasons` (`interrupted` or `error` when a stream did not finish),
  `server.address` and `server.port` (the upstream), `error.type` on failure, and
  `gen_ai.usage.*` including `cache_read.input_tokens`, `cache_write.input_tokens` and
  `reasoning.output_tokens`. The provider name is the well-known value for the endpoint's
  protocol and host: `openai`, `azure.ai.openai`, `azure.ai.inference`, `anthropic`,
  `gcp.gemini`, `gcp.vertex_ai`, `aws.bedrock`, `x_ai`, `deepseek`, `groq`, `mistral`,
  `perplexity`, `cohere`, `moonshot_ai`, `ibm.watsonx.ai` or `ollama`; other
  OpenAI-compatible servers report `openai`, and an endpoint's `otel_provider_name` overrides
  it. The same attributes appear on the `connectllm.genai` tracing events. An incoming
  `traceparent` parents the span, and the span's context is sent upstream on every call. The
  exporter uses the upstream proxy and CA settings and logs failed exports.
- **EWMA route state**: `ewma_state_path` restores route latency and error statistics at startup and
  saves them atomically on graceful shutdown.

---

## Configuration Reference

[`connectllm.example.toml`](../connectllm.example.toml) covers server limits, upstream transport,
the ledger key, metrics auth, fallback pricing, the `anthropic-beta` allowlist, local runtimes
(`ollama_native`, `llamacpp_native`, `vllm_native`), cloud backends (`open_responses`,
`anthropic_messages`, `gemini_interactions`, `bedrock_converse`, `bedrock_invoke`, `vertex_generate`, `azure_openai`, `rerank`), signed
catalogs, EWMA persistence, OTLP export and virtual keys. `bedrock_invoke` is `bedrock_converse` with
Claude chat sent through InvokeModel (system messages in place, tool changes and block binding
need it) and takes the same options.
Local runtime presets infer locality only on loopback. Use `local = true` to assert an approved
internal deployment. In gateway configuration, local endpoints default to ZDR and an explicit
`zdr = false` overrides that default. Bedrock and Vertex are remote by default. Confirm the
deployment's logging, storage and retention settings before opting into `zdr = true`. SDK
cloud batch adapters additionally require `with_batch_zdr(true)` for ZDR-constrained jobs.

## Multiple processes and accounting

A ledger has one active gateway writer. Keep it on durable local storage and attach the matching ledger key to the active instance. During failover, fence the old process, restore a consistent snapshot including committed WAL data if necessary, verify the ledger and inspect pending amounts before readmitting traffic. Rate windows are in memory and restart empty. Do not mount a SQLite file read-write on several replicas.

Independent replicas can own disjoint virtual keys with separate ledgers. Assign each key to one writer and route follow-up requests to that writer. If a tenant spans regions, divide its allocation into explicit per-region caps whose sum fits its allowance. Rebalance only after stopping admissions and checking outstanding work. This arrangement cannot enforce a dynamic global token window or a shared spend pool. That requires an external coordinator with atomic reservation, idempotent settlement, reconciliation and failure handling. No Postgres or Redis backend is bundled.

### Background reservations and invoice comparison

For capped keys, the amount remaining after a queued submission or interrupted stream stays committed under `background:<response-id>`. The transfer shares a transaction with the submission event. The next terminal retrieval or cancellation that supplies usage retires the hold and charges the unbilled delta. A duplicate retrieval adds nothing. The summary includes pending amounts. A record with a matching outstanding reservation is protected from normal age and count eviction.

Track submission IDs and poll outstanding jobs from the owning application. There is no automatic background poller. If the upstream no longer has the response, keep the hold until an operator can establish final usage. With the writer stopped, reconcile a `background:` hold with **cumulative** verified totals. Include the already billed portion. The ledger calculates the delta. Old submissions settled by earlier releases have no retroactive hold. Review them before upgrading.

For offline comparison, export provider charges as CSV with columns `utc_day,endpoint,model,microdollars`. Map the provider deployment to the configured endpoint ID and use the recorded model name. Repeat rows are summed. Use an offline SQLite backup and supply its matching ledger key through normal CLI configuration.

```sh
python3 scripts/reconcile_spend.py backup.db provider.csv 2026-12-01 2026-12-07 \
  --binary target/release/connectllm > differences.csv
```

The script first runs ledger verification. It compares integer microdollars by inclusive UTC settlement day, endpoint and model, and flags unmatched rows. Exit code 1 signals differences or pending holds, including holds outside the date range. Treat the output as a review queue. A provider may invoice by creation day, use different model IDs or include charges beyond token usage. The tool never imports adjustments or changes balances.

## Prompt caching and replica affinity

The SDK and gateway default to `prompt = "auto"` and `affinity = "auto"`. These controls do not save completed answers. On translated requests the engine can derive an affinity key from a leading system message of at least 4096 bytes followed by a single user message. This is a heuristic. It skips generated hints for ZDR endpoints, scanner matches, existing preferences, tools and complex histories. Native relay leaves the provider body alone.

- First-party OpenAI adapters can set a routing key for eligible models with a catalog read discount. Models with automatic routing keep their provider defaults. See [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching).
- Compatible servers and Azure deployments default to implicit handling. Set endpoint `prompt_cache = "key"` only after confirming support. [Gemini implicit caching](https://ai.google.dev/gemini-api/docs/caching) needs no generated breakpoint.
- `prompt = "repeated"` also permits a five-minute breakpoint on eligible [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) and [Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html) requests. It requires a repeated prefix within five minutes and catalog rates where a write plus a read costs less than two ordinary inputs at base rates. A subsequent read is never guaranteed. A process tracks up to 4096 prefix digests. Use `prompt_cache = "implicit"` to suppress generated hints on an endpoint.
- LocalFirst uses a stable hash to break ties among equal-ranked replicas of the same model. Set `affinity = "off"` for ordinary tie breaking. To disable generated hints separately use `prompt = "off"`. The SDK equivalents are `with_cache_affinity(false)` and `with_cache_policy(CachePolicy::Off)`.

### Opt-in exact response caching

The CLI and gateway compile `response-cache` by default. Use `--no-default-features` to omit it. **Response storage is off until configured.** A provider name or temperature setting alone cannot establish freshness or permission to retain outputs.

```toml
[cache]
prompt = "auto"
affinity = "auto"

[cache.responses]
mode = "request"
ttl_seconds = 60
max_memory_mb = 8
# sqlite_path = "/private/service/cache.sqlite"

[cache.responses.revisions]
production = "deployment-42"
```

Replace `production` with an endpoint ID. In request mode send `x-connectllm-cache: allow`. The old top-level `enable_response_cache = true` enables request mode with the default memory settings. In `auto` mode eligible calls to listed endpoints participate automatically. Send `x-connectllm-cache: bypass` or a Cache-Control header to skip reuse. Change the revision after changing a model, tokenizer, upstream account or deployment. Never recycle revisions while old records might exist.

Use a distinct virtual key per privacy boundary. Keys, endpoint, revision, operation, model and request content partition entries. Only pinned or single-candidate authenticated calls qualify. ZDR endpoints, ZDR routes and scanner matches bypass reuse. Pattern matching cannot guarantee that an output is safe to retain.

- Native and translated Chat Completions require identical body bytes, plain string user or system messages, zero temperature, `store: false` and no streaming. Only the model, messages, temperature, storage, streaming and output limit fields qualify. Only ordinary single-choice text stop replies qualify. Tools and provider beta options bypass reuse.
- Embeddings and reranking require deployment revisions even in request mode. Keys include normalized request parameters. Enable only for stable deployments.
- All backends limit each request and response to 64 KiB. Memory and SQLite each hold up to 4096 entries. TTL runs from insertion. The payload budget excludes allocator overhead and database pages. Memory is process-local. Optional SQLite stores plaintext outputs in a dedicated database. Provide a private existing parent directory and deployment revisions. Expiry prevents reuse immediately. Cleanup happens on later writes and does not securely erase file contents.
- Concurrent misses within a process wait for the first settled successful result. Failure or cancellation releases the next caller. Hits still pass admission, consume a request slot and record a zero-cost `cache_hit` with no upstream tokens. Chat replays the original ID and usage. Look for `x-connectllm-cache: hit` on the response.
- Prometheus counters under `connectllm_response_cache_` track hits, misses, bypasses, waits, evictions, storage errors, estimated savings in microdollars and cumulative original latency in milliseconds. Original latency is a proxy for work avoided.

Embedded gateways can configure `GatewayState::set_semantic_key` after enabling revisioned memory storage. This local callback maps a single translated user message to an application-defined equivalence class. Return `None` to bypass. A caller must send `x-connectllm-cache: semantic`. Equal classes can replay an answer, so use a narrow, tested mapping. These entries stay separate from exact matches. No similarity model runs by default.

### Shared Redis and Valkey storage

Build with `cargo build --locked --release -p connectllm-cli --features redis-cache`. Embedded users enable the same feature on `connectllm-gateway`. This pulls in [Fred](https://docs.rs/crate/fred/10.1.0) with its key interface and Rustls. The library SDK and default gateway builds omit this dependency.

Select a single trusted server and set the connection URL in the gateway process environment. Use `rediss://` for remote connections. Plain `redis://` is accepted for localhost and 127.0.0.1. For local testing with a disposable service, use `export CONNECTLLM_REDIS_URL=redis://127.0.0.1:6379/0`. Keep credentials out of TOML. Percent-encode special characters in user names and passwords. Omit URL query strings and fragments.

```toml
[cache.responses]
mode = "request"
ttl_seconds = 60

[cache.responses.revisions]
production = "deployment-42"

[cache.responses.redis]
url_env = "CONNECTLLM_REDIS_URL"
namespace = "support-production"
timeout_ms = 100
```

Replace `production` with an endpoint ID. Revisions are mandatory even in request mode. Omit `sqlite_path`. Send `x-connectllm-cache: allow` for eligible calls, or choose `mode = "auto"` to reuse eligible responses by default on listed endpoints. Use the same namespace, endpoint IDs, revisions, TTLs and virtual key identities on instances intended to share results. Give each environment a separate namespace of 1–64 ASCII letters, digits, underscores or hyphens.

- Keys use `connectllm:<namespace>:responses:v1:<digest>`. Values include the original response, cost and latency. Treat the server, backups and all writers as trusted. Restrict access to this key prefix. The client uses GETRANGE and SET with expiry, plus connection setup commands. Consider persistence and backup policy before enabling this feature.
- Redis enforces expiry and capacity. Configure the server memory budget and eviction policy independently of `max_memory_mb`. The gateway detects oversized entries with a bounded read. A hit does not refresh expiry.
- Missing or invalid connection settings stop gateway configuration. Connections open lazily. Each operation has a deadline of 1–5000 ms, default 100 ms. If storage times out or fails, normal provider dispatch and accounting continue. Watch `connectllm_response_cache_storage_errors_total`. A cache outage may increase upstream spend.
- Only completed results are shared. Simultaneous misses on different replicas can each dispatch. Ledger ownership, budgets, rate limits and in-flight request coordination remain separate. Cluster discovery, Sentinel and semantic matching are outside this backend.

To run the real service test, point `CONNECTLLM_TEST_REDIS_URL` at a disposable instance and run `cargo test --locked -p connectllm-gateway --features redis-cache --test gateway_hardening redis_shared -- --ignored`. It writes short-lived entries under a unique test namespace.

### Latency and terminal delivery

Use `histogram_quantile(0.95, sum by (le, endpoint, model) (rate(connectllm_request_duration_seconds_bucket[5m])))` for p95 metered latency. The existing latency counters remain available. Correlate structured `connectllm.genai` events by request ID, key ID, endpoint, usage source and spend. Per-key identifiers stay out of histogram labels.

Translated streams wait for settlement before emitting the final success frames. Native Responses also waits at its success terminal event. A failed write can interrupt a response whose HTTP headers were already sent. For other native streams, provider finish reasons can precede usage chunks. Consume them to EOF and monitor ledger health separately.
