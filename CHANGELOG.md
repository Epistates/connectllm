# Changelog

All notable changes to ConnectLLM are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.2] - 2026-12-28

ConnectLLM now supports Grok 4.5, 4.6 and 4.7 in its model catalog. The `xai-flagship` alias resolves to `grok-4.7`.

- The xAI Responses preset uses Grok's web search filters and code interpreter options.
- Encrypted reasoning and hosted tool results stay with the issuing provider when switching between xAI and OpenAI.
- Usage includes provider-reported costs and hosted tool counts when available.

### Upgrading

Update all direct ConnectLLM dependencies together to 0.4.2. Default features are unchanged.
Older Grok items tagged with the shared Responses protocol are skipped on Grok replay because their origin cannot be verified. Start a fresh session if you need to rebuild that context.

See [provider configuration](https://github.com/Epistates/connectllm/blob/v0.4.2/docs/providers-and-auth.md) for details.

## [0.4.1] - 2026-12-25

The Rust SDK now supports OpenAI media, files, vector stores, background responses,
batches and WebSocket sessions for Realtime, Live and Responses.

This release updates workspace dependencies, including Tokio 1.55 and quick-xml 0.43.
The earlier [v0.4.0 source tag](https://github.com/Epistates/connectllm/tree/v0.4.0) was never published to crates.io.

### Upgrading

- Update all direct ConnectLLM dependencies together to 0.4.1. Default features are unchanged.
- Enable `openai-native` on `connectllm` to use `connectllm::openai::OpenAi`.
  Native calls go directly to the configured API and bypass gateway budgets,
  routing, caching and recording. Set spending limits at the provider.

See [Native OpenAI resources](https://github.com/Epistates/connectllm/blob/v0.4.1/docs/support.md#native-openai-resources) for usage and lifecycle details.

## [0.3.0] - 2026-12-19

ConnectLLM 0.3.0 adds standalone provider development, route previews and optional shared response caching. It also changes how the gateway reserves spend for background work.

### Upgrade from 0.2.x

- Update all direct ConnectLLM dependencies together to 0.3.0. The workspace uses exact internal versions. Plugins must return the requested endpoint ID.
- Review queued background submissions before upgrading. Existing ledgers cannot reconstruct outstanding holds for previously queued work.
- LocalFirst now uses stable prefix affinity among equivalent replicas. CacheSticky uses rendezvous hashing. Existing mappings can change. Set `[cache]` options `affinity = "off"` and `prompt = "off"` to disable automatic LocalFirst affinity and generated prompt hints.
- The gateway and CLI include the response cache by default. **Response storage remains off until configured.** Use `--no-default-features` to omit the cache. Enable `redis-cache` for shared storage.

### Added

- Scaffold and test providers with `connectllm provider init`, `list` and `check`. Declare models and pricing in TOML or use the shared SDK and gateway plugin API. The new `connectllm-provider-kit` and `connectllm-conformance` crates support independent adapters.
- Preview eligible chat targets and compare estimated cost, first-token latency or completion latency. Local readiness checks output headroom and probes candidates concurrently.
- Reuse eligible responses in memory, SQLite, Redis or Valkey. Deployment revisions, virtual key isolation and TTLs control reuse. Concurrent requests within a process can share a settled result. Embedded gateways can define equivalence classes in memory.
- Add explicit user text redaction, duration histograms, invoice comparison, reproducible loopback benchmarks and a tested protocol matrix.

### Changed

- Stage streaming VCR recordings incrementally and encode file-backed OpenAI and Anthropic batches one row at a time.

### Fixed

- Preserve reservations for capped background work across restarts and account for fallback model pricing under a cap.
- Include response-header time in streaming latency, apply midstream cooldowns, preserve cumulative error usage and settle translated streams before terminal success.
- Pass beta options to the selected adapter and restore isolated engine feature tests.

## [0.2.1] - 2026-12-19

### Added

- Rate-limit state from response headers: `ResponseMeta::rate_limits` (a `RateLimits` with
  `requests`, `tokens`, `input_tokens` and `output_tokens` windows, each a `RateLimitWindow` of
  `limit`, `remaining` and `resets_in_ms`) is set from Anthropic's `anthropic-ratelimit-*`
  headers and the `x-ratelimit-*` headers of OpenAI and compatible endpoints, on a chat
  response and on a stream's final `MessageEnd`. `RateLimits::tightest` names the bucket
  closest to its limit and `RateLimitWindow::used_fraction` says how full it is. Providers
  that send no such headers leave it `None`.
- `LlmError::is_budget_refusal` and `LlmError::budget_exceeded` tell a call that ConnectLLM's own
  budget cap refused (a per-call cap, the global cap, or an accounting sink saying no) from a
  provider's quota or billing error, which is also `QuotaExceeded`. `ErrorProvenance` gains
  `budget_refusal` for it. The gateway reports such a refusal as `budget_exceeded` instead of
  `upstream_quota_exceeded`, since the provider was never asked.
- An Anthropic request whose tools share a name is refused before it is sent, with a message
  naming the clash. The usual cause is a function tool named `web_search` or `web_fetch` next
  to the provider-run tool of that name, which Anthropic otherwise rejects with only "Tool
  names must be unique".
- LM Studio reasoning settings: `LocalModelInstance` gains `reasoning_levels` and
  `reasoning_default`, read from the `capabilities.reasoning` that LM Studio's model list gives
  (some of `off`, `on`, `low`, `medium`, `high`, `xhigh`). A chat with a reasoning effort now
  sends the nearest setting the model lists, on both the native and the OpenAI-compatible
  endpoint, and reports it in `meta.warnings`, so a model with no `medium` no longer makes LM
  Studio fall back to `on` and log a warning. `Minimal` and `Max` are the lowest and highest
  setting the model has, `xhigh` is reachable on the native endpoint, a model that lists only
  `on` and `off` is sent no effort, and a `Strict` call is refused instead of changed. A raw
  `reasoning` or `reasoning_effort` in `extra_params` is left alone. The list is asked for once
  per model every five minutes.

### Fixed

- Attempt receipts retain server tool fees and 30-minute and 12-hour cache writes. Native
  Anthropic streams now use the SDK's cumulative usage accounting.
- Background retrievals settle final usage before delivering the completion. Concurrent
  retrievals rely on the ledger transaction to bill once.
- Gateway reservations use the resolved model's output limit even with routing suffixes.
- OpenAI Chat streaming preserves upstream HTTP error bodies. Cancellation after a chat's
  final event no longer produces a second terminal event.
- Startup verification populates the writer's balance cache. Bedrock decoding moves the
  buffered tail once per chunk, and raw streaming and model discovery avoid extra copies.
- A chat to an LM Studio model with reasoning effort `None` sent `off` on the OpenAI-compatible
  endpoint, which rejects it (HTTP 400, "Invalid 'reasoning_effort' value: 'off'"). That endpoint
  now gets `none`; the native endpoint still gets `off`.

## [0.2.0] - 2026-12-16

### Added

- Observed context windows, kept per endpoint and model. `Client::observe_context_window(endpoint,
  model, window)` records the window a provider reported for a model on an endpoint, only ever
  lowering it. `observed_context_window(endpoint, model)`, `observed_context_windows` (as
  endpoint, model and tokens), `clear_observed_context_window(endpoint, model)` and
  `clear_observed_context_windows` read and clear them, and `Client::context_window(endpoint,
  model)` gives the catalog window lowered to the observed one. The same model on another
  endpoint keeps its own window. The observation lasts for the client's lifetime and is applied
  on top of the catalog and endpoint listings, so a refresh or rediscovery cannot raise it
  again. It shows in `Client::capabilities`, `ChatModel::capabilities` for the client,
  `list_models`, `list_local_models`, local routing's fit check and the gateway's model list for
  live endpoints.
- Consuming `with_*` setters (all `#[must_use]`) for the config types a host builds by hand,
  which are `#[non_exhaustive]` and so cannot be written as struct literals from another crate:
  `ReasoningConfig`, `CacheControl::with_ttl`, `LocalModelInstance` (also new `new`),
  `DiscoveredModel` (also new `new`), `FallbackModel`, `RerankRequest::with_top_n`,
  `ToolDefinition::with_strict` and `with_cache_control`, `ModelDiscoveryOptions`,
  `ModelCapabilities`, `CatalogModelEntry` (also new `new` and `with_aliases`), `RetryPolicy`,
  `LocalRoutingThresholds` and `TransportConfig` (with `with_default_header`). These structs
  stay `#[non_exhaustive]`, so adding a field later is not a breaking change; the setters, `new`
  and `Default` are how other crates build them.
- The client learns a window by itself when a chat or stream call fails with
  `LlmError::ContextOverflow` carrying a limit and the endpoint that refused (limits under 1,024 tokens are ignored; an
  overflow with no endpoint is not learned from). Turn it off with
  `ClientBuilder::with_context_window_learning(false)`.
- Anthropic preserved thinking (Fable and Mythos 5.1 and later, Opus, Sonnet and Haiku 5.5 and
  later), where each thinking block is bound to what came before it:
  - `ModelCapabilities::preserved_thinking` (and `with_preserved_thinking`) says a model
    runs the prefix check. The adapters read it from the model id, dated ids and Bedrock ids
    included; the built-in catalog sets it for `claude-fable-5-2`, `claude-fable-5-1`,
    `claude-opus-5-5`, `claude-sonnet-5-5` and `claude-haiku-5-5`, and `Client::capabilities`
    and the client's `ChatModel::capabilities` also read the catalog, so an alias such as
    `claude-fable` reports it.
  - `ReasoningConfig::prefix_mismatch_behavior` (`with_prefix_mismatch_behavior`) with the new
    `PrefixMismatchBehavior { Error, DropBlock }` sends
    `thinking.block_binding.prefix_mismatch_behavior` and its beta
    `thinking-binding-controls-2026-08-01` on Anthropic Messages (also for token counting and
    batches) and on Bedrock Converse (`additionalModelRequestFields`, with `anthropic_beta`).
    A request that sets it and turns thinking off fails with `LlmError::InvalidRequest` before
    it is sent, instead of a provider 400.
  - `ResponseMeta::input_transformations` lists the thinking blocks the provider dropped or let
    through (`InputTransformation::ThinkingDropped`, `ThinkingMismatchAllowed`, and `Other`
    for any entry of another type, kept verbatim), from a unary body or a stream's
    `message_start` and final `message_delta`. On a stream it is set on `MessageEnd`.
  - `LlmError::ThinkingBindingMismatch { message, path, provenance }` for the 400 "The block is
    bound to a different conversation", with the path the provider named. A host recovers by
    sending that conversation with `PrefixMismatchBehavior::DropBlock`; ConnectLLM does not do
    it by itself.
- Mid-conversation system messages. `Message::clear_at` (`ClearAt { Never, NextUserMessage }`;
  `Message::system_in_place`, `system_reminder`, `with_clear_at`) marks a `Role::System` message
  to be sent in place as a `role: "system"` entry in `messages` instead of in `system`, so new
  instructions only add to the conversation and earlier thinking stays valid. A turn-scoped one
  sends `clear_at` with the beta `mid-conversation-system-clear-at-2026-08-21`. Messages
  without `clear_at` still join `system`. A protocol or model that cannot keep one in place
  gets its text as a user message at the same position, with a warning, and never moves it
  into the system prompt (see Changed); `Strict` fails with `UnsupportedCapability`.
- `ModelCapabilities::mid_conversation_system` (`with_mid_conversation_system`; false when
  absent from older JSON): whether the model takes system messages in the middle of a
  conversation. Anthropic Messages reads it from the model id (Fable and Mythos 5, Opus 4.8 and
  later, Sonnet and Haiku 5.5 and later; not Sonnet 5), the built-in catalog says the same, and
  `Client::capabilities` reads the catalog for aliases on Anthropic Messages and Bedrock
  InvokeModel endpoints. Bedrock Converse always reports false. Use it instead of
  `preserved_thinking` to decide whether to send `clear_at` messages.
- `ChatRequest::misplaced_system_messages` returns the `MisplacedSystemMessage { index, reason }`
  entries for in-place system messages the Anthropic API rejects: first in the conversation,
  right after an assistant turn (other than one ending in a server tool result), or right
  before a user message (a run of consecutive ones is checked together). Anthropic Messages and
  Bedrock InvokeModel now fail such a request with `InvalidRequest` naming `messages[N]`
  instead of sending it to be answered with a 400.
- `BedrockInvokeAdapter` and `WireProtocol::BedrockInvoke`: Claude chat on AWS Bedrock through
  `InvokeModel` and `InvokeModelWithResponseStream`. The body is the Anthropic Messages body
  with `anthropic_version: "bedrock-2023-05-31"` and the betas in `anthropic_beta`; the model id
  is in the URL (inference profiles and the Converse signer are reused); the stream is AWS
  EventStream whose `chunk` frames hold base64 Messages events, read by the Anthropic stream
  decoder. Everything the Messages encoder does works there: system messages in place,
  `clear_at`, tool changes and deferred tools, `thinking.block_binding`, citations. Choose it
  for Claude when a conversation needs what Converse cannot carry; keep Converse for other model
  families. The client builder has `with_bedrock_invoke`, `with_bedrock_invoke_custom`,
  `with_bedrock_invoke_default` and `with_bedrock_invoke_api_key`; the gateway has the protocol
  `bedrock_invoke`, with the same options as `bedrock_converse`. Embeddings, rerank, token
  counting, discovery, batch and pass-through of such an endpoint are the Converse adapter's.
  Thinking signatures it returns carry the `anthropic` protocol.
- `ChatRequest::provider_betas` (`with_provider_betas`): beta flags for one request. Anthropic
  Messages adds them to the `anthropic-beta` header after the adapter's configured and derived
  flags (each once; an entry may be a comma list; a newer beta of a family the encoder derives
  suppresses the older), Bedrock InvokeModel to the body's `anthropic_beta`, and Bedrock
  Converse to `additionalModelRequestFields.anthropic_beta` for Claude models. Every other
  protocol leaves them out with a warning, or fails under `Strict`.
- Gateway: a translated (non-pass-through) request now carries the client's `anthropic-beta`
  flags in `ChatRequest::provider_betas` when it goes to an Anthropic Messages, Bedrock
  InvokeModel or Bedrock Converse endpoint, so fields such as `context_management` keep the beta
  that enables them. The pass-through rule applies: an unpriced beta (`code-execution-`,
  `skills-`) that `anthropic_beta_allowlist` does not list is refused with a 400 naming it.
  Routes that choose the endpoint by smart routing (no pinned or default endpoint) do not get
  them, because the endpoint is not known yet; other upstreams never receive them.
- The gateway's Anthropic dialect maps `thinking.block_binding` and a system message's
  `clear_at` into the request, and returns `input_transformations` on the message and on the
  final `message_delta` of a stream.
- Gateway: OpenAI Responses background mode on a native pass-through. A `background: true`
  request to a route that passes through to an `open_responses` endpoint is forwarded, and the
  gateway serves `GET /v1/responses/{id}` (with `stream=true` and `starting_after=N` to resume
  the event stream, and `include`), and `POST /v1/responses/{id}/cancel` by forwarding them to
  the endpoint that holds the response. Only the key that submitted a response can reach it,
  and only while the ledger keeps its record (the newest 10,000, none older than 30 days; the
  records survive a restart, see Fixed). The submission is billed
  at the input estimate (a streamed one at what the stream showed); the first fetch that shows
  the response stopped bills the rest of the provider's usage. Each record keeps what has been
  billed for its response, and every event bills only what is left, so the usage is billed once
  whichever connection reports it first. A zero-retention route or endpoint refuses `background`
  with a 403, and any route that cannot pass it through still answers 400 and names it.
- Gateway: `gemini_stream_resume` and `gemini_max_continuations` on `gemini_generate` and
  `vertex_generate` endpoints turn on stream resume from a checkpoint and set the continuation
  budget. Other protocols reject them. `EndpointEntry::gemini` is now public, so a host that
  builds a `GeminiAdapter` with `with_stream_resume` can register it.
- `.github/workflows/release.yml` publishes the five crates in dependency order when a `v*`
  tag is pushed, with crates.io Trusted Publishing, after the same checks as CI. `RELEASING.md`
  lists the crates.io settings each crate needs.
- Mid-conversation tool changes and deferred tools, so tools can change without invalidating the
  thinking already in a conversation:
  - New `ContentBlock::ToolAddition { tool: ToolOffer }` and `ContentBlock::ToolRemoval { tool:
    ToolReference }` for a `Role::System` message (`Message::system_tool_changes`,
    `ContentBlock::add_tool`, `offer_tool`, `remove_tool`). `ToolReference` is `Tool`,
    `McpTool` or `McpToolset`; `ToolOffer` is `Reference`, `Definition(ToolDefinition)` or
    `Raw` (a definition the IR does not model, such as an `mcp_toolset`, kept verbatim).
  - New `ToolDefinition::defer_loading` (`with_defer_loading`), sent as `defer_loading`.
  - Anthropic Messages sends the blocks as `tool_addition` and `tool_removal` entries of an
    in-place `role: "system"` message, and adds the beta by itself: `inline-tools-2026-09-15`
    when a change defines a tool, `mid-conversation-tool-changes-2026-07-01` when it only
    names declared tools, plus `mcp-client-2026-09-15` for an `mcp_toolset`. A tool change in
    a turn-scoped (`clear_at: next_user_message`) message, or in a user or assistant message, is
    an `InvalidRequest` before the request is sent. The same applies to token counting and
    batches.
  - Every other protocol (OpenAI Chat and Responses, Gemini, Gemini Interactions, local
    runtimes, Bedrock Converse), and an Anthropic model that takes no system message in the
    middle of a conversation, folds the changes into the request's tool list: added tools join
    it, removed tools leave it, offering a declared tool changes nothing, and MCP references and
    definitions that are not plain function tools are dropped. `defer_loading` is cleared, so
    deferred tools are sent as ordinary ones. Each of these adds a warning to
    `ResponseMeta::warnings`; under `DegradationPolicy::Strict` the request fails with
    `UnsupportedCapability` (`mid-conversation tool changes`, `tool defer_loading`).
  - The gateway's Anthropic dialect reads `tool_addition` and `tool_removal` blocks in system
    messages and `defer_loading` on tools.
- Bedrock Converse and preserved thinking, from the published Converse and Bedrock user guide
  shapes (nothing was run against Bedrock):
  - A request that sets `prefix_mismatch_behavior` also sends
    `additionalModelResponseFieldPaths: ["/input_transformations"]`, and
    `ResponseMeta::input_transformations` is read from `additionalModelResponseFields` on a
    Converse response and from `messageStop` on a ConverseStream. The AWS guide says Converse
    returns the array; a report on re:Post says ConverseStream does not send it in
    `messageStop`, so on a stream it may stay empty.
  - Converse `citationsContent` blocks decode to a `Text` block whose `citations` hold the
    Converse citations (`Citation::protocol` is `bedrock`; `kind` names the location, `title`
    is typed, and `source`, `sourceContent` and `location` stay in `extra`), and ConverseStream
    `citation` deltas become `StreamEvent::Citation` with the whole citation. An assistant turn
    with such a block is sent back as `citationsContent`.
  - A document that carries Anthropic's `citations: {"enabled": true}` and `context` (see the
    new `extra` on media below) sends `citations` and `context` on the Converse `document`.
- Fields of Anthropic `document`, `image` and `tool_result` blocks that the IR does not
  model (`title`, `context`, `citations` and what Anthropic adds later) are kept: new `extra` on
  `ContentBlock::Media`, `ContentBlock::ToolResult` and `ToolResultContent::Media`, and new
  `ToolResultContent::Opaque { provider, item }` for the `search_result` and `tool_reference`
  parts of a tool result and for a media part with a source the IR does not model. The gateway's
  Anthropic ingress fills them, the Anthropic adapters send them back, and a document or image
  with a source type the IR does not model (a `content` document) stays whole as an
  `ContentBlock::Opaque`. Other protocols drop an Anthropic-only tool result part with a
  warning.


### Breaking

- A 400 that says a thinking block "is bound to a different conversation" is now
  `LlmError::ThinkingBindingMismatch` (still `HaltPipeline`) instead of `LlmError::InvalidRequest`;
  code that matched `InvalidRequest` for it must match the new variant too. On the gateway it is
  still a 400, with the code `thinking_bound_to_a_different_conversation`.
- `RawTransport::send_raw_stream` and `Client::send_raw_stream` return a non-2xx upstream
  response as a response, as `send_raw` does, instead of failing with the mapped error: the
  status, all headers (`retry-after`, request ids, `content-type`) and the body, read up to
  `max_response_bytes` and handed over as one chunk. A proxy can forward a 400 context-length
  error or a 429 unchanged. An error body over the limit still fails the call. Code that matched
  on the error from `send_raw_stream` must now check `status`.
- `ContentBlock::Text` has two new fields, `citations` and `extra`, and `ContentBlock::ToolUse`
  has a new field, `extra`. Code that builds either variant with a struct literal must add them
  (`ContentBlock::text(..)` and `Default::default()`), and a pattern that names every field needs
  `..`. `StreamEvent::Citation` has a new `citation` field and `StreamEvent` has a new variant,
  `BlockExtra`. The serialized forms are unchanged when the fields are empty, and older JSON
  without them still reads.
- Gateway: pass-through now forwards the client's `anthropic-beta` header exactly as sent. Before,
  `anthropic_beta_allowlist` (empty by default) dropped every beta it did not list, which left
  body fields such as `context_management` without the beta that enables them. The allowlist
  now has one job: the code execution (`code-execution-*`) and skills (`skills-*`) betas are
  billed by container time, which the ledger cannot see, so a request that names one is refused
  with a 400 that names it, unless that exact value is listed in `anthropic_beta_allowlist`
  (listing it accepts the cost risk). Every other beta is forwarded, including fast mode, which
  is priced from the speed the response reports in `usage.speed`, and betas this version does
  not know. A beta is never removed from the header. `GatewayState::anthropic_beta_allowlist`
  has the same meaning.
- Gateway: a Responses request with `background: true` is no longer always a 400. See Added.
- `ContentBlock::Media` and `ContentBlock::ToolResult` have a new field, `extra`, and
  `ToolResultContent::Media` has a new field, `extra`. Code that builds them with a struct
  literal must add `extra: Default::default()`, and a pattern that names every field needs
  `..`. `ToolResultContent` has a new variant, `Opaque`, and `ContentBlock` has the new variants
  `ToolAddition` and `ToolRemoval`; both enums are `#[non_exhaustive]`, so a `match` with a
  wildcard arm is unaffected. The serialized forms are unchanged when the fields are empty.
  `ToolDefinition::defer_loading` is a new field of a `#[non_exhaustive]` struct and reads as
  `false` from older JSON.
- `ChatRequest::provider_betas`, `ModelCapabilities::mid_conversation_system` and
  `WireProtocol::BedrockInvoke` are new on `#[non_exhaustive]` types, so code outside the crates
  is unaffected; older JSON without the fields reads as empty and false.
- An Anthropic model that takes no system message in the middle of a conversation no longer
  drops one; see Changed for what it sends.
- Gateway: the ledger schema is now v5 (`LEDGER_SCHEMA_VERSION`), for the background response
  records (see Fixed). A read-write open upgrades a v2 to v4 ledger in place; after that, 0.1
  builds refuse it, so back the ledger up before upgrading if you may need to roll back.
- `ContentBlock::Text` has a new field, `provider_item` (a JSON object map), and
  `StreamEvent` has a new variant, `TextItem`. Code that builds the variant with a struct
  literal must add `provider_item: Default::default()`, and a pattern that names every field
  needs `..`. The serialized form is unchanged when it is empty, and older JSON reads.
- `ReasoningBlock::summary` is now `Vec<String>`, one string per summary part, instead of
  `Option<String>`; no summary is an empty vector. New `ReasoningBlock::summary_text()` gives
  the parts joined with `ReasoningBlock::SUMMARY_PART_SEPARATOR` (a blank line) for display.
  It serializes as an array of strings and is left out when empty; JSON from 0.1 with a single
  string (or `null`) still reads, as one part (or none). `StreamEvent::ReasoningDelta` has a
  new field, `summary_index`, the part a `summary_delta` extends (0 for providers without
  parts; left out of the JSON when 0, and read as 0 when absent). Code that builds the variant
  with a struct literal must add it, and a pattern that names every field needs `..`.

### Changed

- OpenAI Responses `message` items keep their `id`, `status` and `phase` (Codex sends `phase`
  with GPT-5 and later) in the text blocks' new `provider_item`, unary and streamed (new
  `StreamEvent::TextItem`), and are sent back as the same items: each message becomes its own
  input item with those fields, where consecutive assistant text used to merge into one
  message without them. Other protocols ignore the field. The gateway's Responses dialect
  renders `phase` (and any other item field but `id` and `status`, which stay the gateway's)
  on its message items, splits text of different upstream messages into separate messages, and
  reads a client's `phase` back.
- The gateway's pass-through always forwards `anthropic-beta` values starting with
  `thinking-binding-controls-` or `mid-conversation-system-clear-at-`, whatever
  `anthropic_beta_allowlist` says. Without them a forwarded `thinking.block_binding` or `clear_at`
  was a provider 400.
- A `role: "system"` message in an Anthropic Messages request to the gateway, when the upstream
  is Anthropic and the request is translated, is sent in place instead of being merged into
  `system`, which changed the prefix of every thinking block after it.
- The gateway's pass-through relays the upstream's error content type, `retry-after`,
  `retry-after-ms`, rate-limit headers and request id, on both the unary and the streaming
  routes. It used to answer every pass-through with a fixed content type and no upstream
  headers.
- New `HttpTransport::send_stream_passing_errors`, the transport call behind it.
- The gateway's Anthropic ingress no longer fails a request with a `tool_result` part of type
  `search_result` or `tool_reference`, or a `document` or `image` with a source other than
  `base64`, `text`, `url` or `file`: they are kept for an Anthropic upstream. An unknown part
  type in a tool result is still refused.
- A text document (`text/plain`) goes to Anthropic Messages as a `text` source, as the client
  sent it, instead of as base64.
- Behaviour change: an in-place system message (`clear_at` set) on a protocol or model that
  cannot keep it in place is now sent as a user-role text message at the same position, with a
  warning, and `Strict` fails with `UnsupportedCapability`. Before, Anthropic models that
  reject them (Sonnet 5, Opus before 4.8, Haiku before 5.5) left the message out, and OpenAI
  Responses, Gemini, Gemini Interactions, LM Studio and Bedrock Converse merged it into the
  top-level instructions, which changed the prefix of everything already sent. A turn-scoped
  message sent this way is not cleared by the next user message, and the warning says so. This
  follows the Anthropic guidance for models that take no system messages. OpenAI Responses now
  sends the message in place in `input` as a `system` item, and OpenAI Chat already did; both
  warn that a turn-scoped one is not cleared. Strict mode failing here is deliberate: under
  `Strict` the text would be sent in a different role than the caller asked for.
- Behaviour change: the `bedrock` feature now also turns on `anthropic`, because
  `BedrockInvokeAdapter` uses the Messages encoder.

### Fixed

- Which stop sequence ended a response was lost. `ResponseMeta::stop_sequence` now holds it,
  unary and streamed, from Anthropic Messages and Bedrock InvokeModel (`stop_sequence`) and
  Bedrock Converse for Claude (a request with stop sequences now also asks for
  `additionalModelResponseFieldPaths: ["/stop_sequence"]`). OpenAI and Gemini do not report
  it. The gateway's Anthropic API renders it: such a turn now ends with
  `stop_reason: "stop_sequence"` and the sequence, where it used to say `end_turn` and null.
- Gateway: background response records (owner key, endpoint, model, what was billed, settled)
  were kept only in memory, so after a restart `GET /v1/responses/{id}` and `/cancel` were 404s
  and the final usage was never billed. They are now kept in the ledger database, in a new
  `background_responses` table (ledger schema v5; v2 to v4 ledgers upgrade on a read-write open,
  and `LEDGER_SCHEMA_VERSION` is now 5). Background usage could also be billed twice: a
  submitting stream that ended after a retrieval had settled the response billed the full usage
  again, and a stream the client left billed its output estimate, which the retrieval billed
  again. Each record now keeps the tokens and microdollars billed for its response so far, and
  every event for it bills only what is left, in the same transaction that updates the record,
  so the order of the connections, a restart or a crash cannot bill the same usage twice. The
  record names the submitting stream's request, so reconciling that stream's hold with
  `AuditLedger::reconcile_pending` after a crash also bills only what is left, and a later
  retrieval does not bill the reconciled amount again. A
  unary submission is recorded in the transaction that bills it. Each row has its own MAC.
  The ledger keeps the newest 10,000 records, none older than 30 days. A gateway on an
  in-memory ledger keeps them only while it runs, as before.
- OpenAI Responses reasoning items with several summary parts were joined into one string and
  replayed as one `summary_text` part, so the model got back a different item than it sent and
  GPT-6.2 and later dropped the reasoning. Each part is now kept and replayed as it came, empty
  parts included, from unary responses and from streams (`reasoning_summary_part.added` and
  `reasoning_summary_text.delta` by `summary_index`; deltas of different parts are no longer
  glued together). Gemini Interactions thoughts replay one summary text item per part. The
  gateway's Responses dialect reads, renders and streams the parts separately, with the right
  `summary_index`, and its Chat Completions, Anthropic and Gemini dialects, which have no
  parts, join them with a blank line in both streamed and unary output (`reasoning_text()` on a
  response does the same). Before, the Responses dialect joined them with a newline and the
  streamed text glued them together. Empty reasoning deltas no longer produce an empty
  `reasoning_content` chunk on the Chat Completions dialect.
- OpenAI annotations were dropped on decode, and so on replay: Responses `output_text`
  annotations were kept only in `raw` (unary) or as `StreamEvent::Citation` events without the
  annotation (streamed, and only `url_citation` and file citations), and Chat Completions
  `message.annotations` and `delta.annotations` were ignored. They now become the text block's
  `citations`, with the wire object kept as it came (`Citation::protocol` `open_responses` or
  `openai_chat`), unary and streamed, for every annotation type. The Responses encoder sends
  `open_responses` citations back as the `output_text` part's `annotations`; Chat takes no
  annotations on input, so Chat citations are not sent back. A streamed response's
  annotations no longer go to `raw.stream_events`. The gateway's Responses dialect renders
  them (unary, and as `response.output_text.annotation.added`) and reads them back from a
  client's `output_text` parts.
- Gateway: an Anthropic or Gemini client served by an OpenAI Responses upstream sent the
  reasoning back with an empty summary, since its API holds only the joined text, so the
  upstream got a different reasoning item than it issued. The reasoning envelope now also
  carries the block's summary parts (a new optional `summary` field; older envelopes still
  read), and they replace the joined text when the history comes back.
- Anthropic text blocks that carry `citations` (web search, web fetch, search results, document
  citations) lost them on decode, in the IR and on encode, and so did any other field the IR
  does not model on a text block and `caller` on a `tool_use` block. Resending such an assistant
  turn differs from what the API returned, which invalidates the thinking after it on models
  with preserved thinking. They now survive every Anthropic path: unary and batch decode, stream
  decode (`citations_delta`, and the fields on `content_block_start`), encode, and the gateway's
  Anthropic ingress and egress (unary and streamed) in translation mode. New
  `ContentBlock::Text::citations` (a `Vec<Citation>`, new `Citation` type in `connectllm-core`
  with the wire object's `type`, `title`, `url`, `cited_text` and the rest in `extra`) and
  `extra` fields on `Text` and `ToolUse` hold them; `StreamEvent::Citation::citation` carries
  the whole citation and `StreamEvent::BlockExtra` the other fields of a streamed block, and
  `StreamAccumulator` folds both into the response, so a streamed Anthropic response no longer
  parks its citations in `raw.stream_events`. Only the protocol that issued a citation replays
  it. A `citations` that is `null` or empty is kept as it came. Gemini grounding is still
  `StreamEvent::Citation` events only.
- Gemini streams that send a thought signature on a later part with empty text, after text that
  already carries a signature or after a tool call, no longer move the signature to the part
  after it on replay. The part is kept as its own part, so the signature stays where Gemini put
  it.

## [0.1.0] - 2026-12-14

First release. All five crates share one version and depend on each other's exact version.
MSRV 1.89, edition 2024.

### Added

- Opt-in chat attempt admission and receipts with per-route pricing, conservative holds,
  bounded delivery and a caller-owned SQLite reconciliation example.

- **`connectllm-core`**: provider-neutral request and response types (`ChatRequest`,
  `ChatResponse`, `ContentBlock`, `ReasoningBlock`, `StreamEvent`), opaque reasoning state
  (`OpaqueToken`) for multi-turn replay, prompt-cache breakpoints with 5-minute and 1-hour TTLs,
  `Usage` with total-input and total-output semantics and separate 5-minute and 1-hour cache-write
  counts, fixed-point microdollar pricing, `LlmError` with `ErrorDisposition`, `TrustedHostPolicy`,
  `SecretString`, W3C `traceparent` on `CallContext`, `StreamAccumulator` (`finish` and the strict
  `try_finish`), and the model traits (`ChatModel`, `EmbeddingModel`, `BatchModel`, `RerankModel`,
  `TokenCountModel`, `ModelLifecycle`, `ModelDiscovery`, `RawTransport`, `BlobStager`).
- **`connectllm-engine`**:
  - `Client` with a fixed interceptor order: cancellation, budget (reserve before the call, settle
    after), concurrency, VCR, retry, then custom interceptors. Every client retries by default;
    retries and failover share one attempt budget.
  - Adapters for OpenAI Responses, OpenAI Chat (including Azure OpenAI and the Groq, DeepSeek,
    Together, Fireworks and xAI presets through `with_provider` and `Provider`), Anthropic
    Messages, Gemini, Vertex AI, Bedrock Converse (with EventStream decoding), HTTP rerank (Cohere,
    Voyage, Jina, vLLM, TEI), local runtimes (Ollama, LM Studio, llama.cpp, vLLM) and in-process
    backends.
  - Cloud credentials without the cloud SDKs: AWS SigV4 (checked against the AWS test-suite
    vectors) with env, profile, SSO, STS `AssumeRole`, web identity, container, `credential_process`
    and IMDSv2 sources; GCP ADC and service-account JWTs; Azure Entra.
  - Routing (`route:fastest`, `route:cheapest`, `route:local-first`, `route:zdr`,
    `route:cache-sticky`, and `:nitro`, `:floor`, `:local`, `:zdr` suffixes) over persisted EWMA
    statistics; the model catalog, Ed25519 catalog signing and the models.dev importer; PII
    scanning and policies; schema normalisation and schema-aligned parsing; provider batch APIs and
    `LocalBatchSpool`; VCR record and replay; a `tower::Service` wrapper.
  - Cargo features per provider and subsystem: `openai`, `anthropic`, `gemini` and `local` by
    default; `vertex`, `bedrock`, `aws-auth`, `gcp-auth`, `azure-auth`, `batch`, `hf-cache`, `vcr`
    and `tower` opt in.
- **`connectllm`**: the facade crate with `core`, `engine` and a 30-item `prelude`, forwarding the
  engine's features.
- **`connectllm-gateway`**: OpenAI Responses, OpenAI Chat, Anthropic Messages and Gemini ingress with
  SSE, embeddings, rerank and the three token-count routes; same-dialect pass-through; virtual keys
  with model and endpoint allowlists, RPM/TPM limits and budgets; PII policy; request size, time and
  concurrency limits; an HMAC-SHA256-chained SQLite audit ledger; Prometheus metrics; OTLP spans
  following the OpenTelemetry GenAI conventions with `traceparent` propagation.
- **`connectllm-cli`**: the `connectllm` binary with `serve`, `models` (alias `vram`), `catalog`,
  `vcr`, `ledger`, `keygen` and `conformance`.
- **Pricing that matches how providers bill**: `ModelPricing` carries long-context tiers
  (`LongContextPricing`, whole request priced at the tier above the threshold), 30-minute and
  12-hour cache writes, `speed:`/`tier:`/`geo:` multipliers and per-call server-tool fees.
  `Usage` reports cache writes by TTL, `server_tool_calls`, `speed`, `service_tier` and
  `inference_geo`. Budget holds reserve at `ModelPricing::upper_bound` for the requested mode.
- **Request and response model**: `ChatRequest` gains `verbosity`, `store`,
  `parallel_tool_calls`, `safety_identifier`, `speed`, `inference_geo` and `builtin_tools`
  (`BuiltinTool`: web search, web fetch, code execution, file search, URL context, or a
  provider's own tool object). `ReasoningEffort::Minimal`, `FinishReason::Refusal` with
  `ResponseMeta::stop_details`, and `ContentBlock::Opaque` / `StreamEvent::OpaqueBlock` for
  provider-native items (server-tool calls and results, MCP calls and approvals, code execution
  parts) that replay verbatim to the protocol that produced them.
- **Provider coverage as of December 2026**:
  - Anthropic and Claude on Bedrock follow a per-model rules table: sampling parameters,
    forced `tool_choice`, thinking off-switches, effort levels, `thinking.display`, prefill and
    fast mode are checked per model, failing under `Strict` or degrading with a warning.
    Server tools, MCP toolsets and refusal details are supported.
  - OpenAI: hosted tools, MCP approvals as opaque items, `prompt_cache_options` TTLs and
    explicit breakpoints, cache-write usage, verbosity and safety identifiers, refusals,
    the Azure OpenAI v1 API (`with_azure_openai_v1*`, Responses and Chat), `/v1/responses`
    batches, xAI on the Responses API and DeepSeek `reasoning_content` replay.
  - Gemini and Vertex: per-model thinking levels, automatic `CONTINUATION` follow-through,
    thought signatures on their original parts, Google Search, URL context and code execution,
    service tiers, `store`, `gemini-embedding-2`, and the Vertex `us`/`eu` multi-region hosts.
  - Local runtimes: llama.cpp router-mode load and unload, LM Studio reasoning levels, and
    explicit warnings where Ollama ignores `tool_choice` or logprobs.
  - Cloud credentials: GCP `external_account` (workload and workforce identity federation),
    `impersonated_service_account` and `external_account_authorized_user`, with the quota
    project header; Azure managed identity, workload identity and sovereign clouds; token
    lifetimes from the issuer with refresh ahead of expiry.
- **Attempt accounting**: `Measurement::NotBilled` for definite provider rejections, which
  settle at zero; signing and credential fetches run outside the attempt; 5xx `Retry-After`
  (including Anthropic 529) is honoured.
- **Batch**: one row-disposition classifier across providers, completeness checks for Bedrock
  (`manifest.json.out`) and Vertex (`completionStats`), Bedrock Converse-format jobs scoped to
  their own output folder, streamed multipart uploads in `S3BlobStager` and `GcsBlobStager`
  (`with_part_size`), and a `LocalBatchSpool` that syncs to disk, recovers stored rows after a
  crash, and processes rows far faster (one append handle and periodic checkpoints per job).
- **Gateway**: dialect translation that follows each API's spec (full Responses and Anthropic
  event sequences, Gemini signatures on their parts, tool-result arrays and media), or answers
  400 when a request can't be translated; dialect-shaped error bodies with `Retry-After` and
  `x-should-retry`; TPM reservations capped at the limit; settlement of in-flight calls at
  shutdown (`shutdown_drain_secs`); per-key `max_concurrent`; `response_write_timeout_secs`
  for stalled readers; a ledger locked to one gateway process with O(1) writes and scans off
  the writer thread; telemetry on the current GenAI conventions (`gen_ai.provider.name` per
  provider, `gen_ai.usage.cache_write.input_tokens`, `error.type`, `server.address`).
- **Anthropic context management**: `ChatRequest::context_edits` (clear tool uses, clear
  thinking, threshold compaction), `compaction` (on-demand summary) and `refusal_fallbacks`
  (server-side fallback models on a policy refusal), with their beta headers added only when
  used. `Usage::iterations` records each compaction pass and fallback attempt, and cost,
  attempt receipts, budget holds and gateway metering price each one at its own model's
  rates. `ResponseMeta` reports `served_by_fallback` and `applied_context_edits`, and a
  `compaction` stop is `FinishReason::Compaction`. The gateway's Anthropic dialect carries
  these fields; other providers drop them with a warning, or fail under `Strict`.
- **Dated pricing**: `ModelPricing::scheduled` (prices that take effect on a date) and
  `time_windows` (hour-of-week multipliers). Calls are priced at the rates in effect when they
  run and budget holds reserve the dearest rate that could still apply. The catalog carries
  the Gemini 3.6 and 3.8 Flash increase on 2027-01-01, Gemini 4 cache writes from 2027-01-12,
  and DeepSeek's off-peak discount.
- **OpenAI data residency**: endpoints on a regional host (`us`, `eu`, `au`, `jp`, `in`, `ae`
  `.api.openai.com`) bill the +10% uplift on the models that carry it.
- **Performance**: PII scanning is linear on long digit runs (a 1 MiB digit run went from about
  94 ms to 1.4 ms with identical results); batch result rows are parsed once; Vertex and
  Bedrock JSONL batch files stream into the stager instead of being read whole; failover
  copies a chat request only for targets that can still fail over.

- **OpenAI background responses**: `ChatRequest::background` with a completion window
  (`soonest`, `2h`, `8h`) and continuation id; `Client::submit_background`,
  `submit_background_stream`, `retrieve_background`, `cancel_background` and
  `resume_background_stream`. The cost is held from submission and settled when the client sees
  the response stop, and the 2h and 8h windows are priced at their discount (`window:`
  multipliers). Other providers refuse background requests.
- **Gateway reasoning envelopes**: reasoning state from one provider (Anthropic signatures,
  Responses `encrypted_content`, Gemini thought signatures) reaches a client of another API in
  a versioned, reversible envelope in that API's own field, and goes back to the provider
  unchanged. An envelope naming a provider the route cannot reach is dropped.

- **Gemini Interactions API**: an opt-in `gemini_interactions` protocol
  (`GeminiInteractionsAdapter`, `ClientBuilder::with_gemini_interactions`, engine and facade
  feature `gemini-interactions`) next to `generateContent`, which stays the default. It reuses
  the Gemini model rules, follows `requires_continuation`, stores nothing unless the request
  asks for storage, chaining or background, and runs background interactions through the same
  `BackgroundModel` API as OpenAI.
- **Gemini long output**: unary Gemini 4 Carbon and Argon budgets above 32,768 tokens are sent
  as 32,768 and continued with the full budget, since Google refuses more without a token.
  `with_stream_resume(true)` resumes a dropped stream from its latest checkpoint; by default a
  dropped stream ends with its partial output and a retryable error instead of a clean finish.
- **More cloud credentials**: AWS-sourced GCP workload identity federation
  (`credential_source.environment_id`), Azure managed identity on Azure Arc (key-file
  challenge) and Service Fabric (TLS pinned to the server thumbprint), and GCP refresh tokens
  that Google rotates are used for later refreshes (in memory; the file is not rewritten).
- **Streams that survive slow and flaky providers**: `request_timeout` is an idle limit on each
  read, so a stream lives as long as chunks keep arriving, while unary requests keep an overall
  deadline. A stream that fails after `MessageStart` but before any content (an Anthropic
  `overloaded_error`, a Bedrock `throttlingException`) is retried and failed over like a setup
  error. A final SSE event without its closing blank line is still dispatched
  (`SseParser::finish_event`). OpenAI Chat parallel tool calls that share an index are kept
  apart by id, and OpenResponses function calls keep arguments that arrive only on
  `output_item.done`.
- **Stream and credential hardening**: a stream cut off before its final usage chunk now ends
  with an error whose `provenance.usage` holds the usage already seen (Anthropic `message_start`,
  Gemini and OpenAI Chat chunks), so budgets and receipts count it; because a call with usage
  on its error is not retried when attempt accounting is off, a stream that drops after that
  usage and before any content is no longer retried then. Frames parsed before an oversized
  SSE event or a corrupt Bedrock EventStream frame in the same chunk are delivered before the
  error (`SseParser::push_bytes_partial`). `TransportConfig::max_stream_bytes` (default 256 MiB)
  fails a runaway stream with a `Transient` error. `DefaultAwsCredentials` no longer holds its
  cache lock during a refresh, so callers with a valid cached entry never wait for it. A
  `GOOGLE_OAUTH_ACCESS_TOKEN` that Google rejected is set aside, so the ADC file or metadata
  server serve later fetches, and the error says so when none is configured.
  `with_ollama`, `with_lmstudio` and `with_llamacpp` refuse a LAN address with an error that
  names the `_trusted` builder and `TrustedHostPolicy::for_local_runtime`.
- **Local runtimes on the LAN**: `TrustedHostPolicy::for_local_runtime` allows plain `http` to
  one configured private IPv4 (RFC 1918) or unique-local IPv6 address at an exact port.
  Requests to `localhost`, loopback and private-network literal IPs skip a proxy named by
  `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY`; an explicit `TransportConfig::proxy_url` still
  applies to every host.

### Security

- Signers sign only for the hosts their policy allows; a policy built from a base URL pins its host
  and effective port. Redirects are never followed. Request paths cannot escape the base URL,
  including through encoded dot segments, and the final URL is re-checked after signing.
- Secrets are redacted in `Debug`, errors and logs, including `credential_process` stderr.
- The gateway checks keys before reading request bodies. Without keys it only binds and answers on
  loopback and requires JSON POSTs. `/metrics` and `/v1/models` require a key when keys exist.
- `unsafe` code is forbidden in every crate; OpenSSL and `native-tls` are banned.

[0.4.2]: https://github.com/Epistates/connectllm/releases/tag/v0.4.2
[0.4.1]: https://github.com/Epistates/connectllm/releases/tag/v0.4.1
[0.3.0]: https://github.com/Epistates/connectllm/releases/tag/v0.3.0
[0.2.1]: https://github.com/Epistates/connectllm/releases/tag/v0.2.1
[0.2.0]: https://github.com/Epistates/connectllm/releases/tag/v0.2.0
[0.1.0]: https://github.com/Epistates/connectllm/releases/tag/v0.1.0
