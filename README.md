# ConnectLLM

[![crates.io](https://img.shields.io/crates/v/connectllm.svg)](https://crates.io/crates/connectllm)
[![docs.rs](https://img.shields.io/docsrs/connectllm)](https://docs.rs/connectllm)
[![CI](https://github.com/Epistates/connectllm/actions/workflows/ci.yml/badge.svg)](https://github.com/Epistates/connectllm/actions/workflows/ci.yml)
[![MSRV 1.89](https://img.shields.io/badge/MSRV-1.89-blue.svg)](https://github.com/Epistates/connectllm/blob/main/Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**One Rust client and one gateway for hosted and local LLMs.**

ConnectLLM puts OpenAI, Anthropic, Gemini, Vertex AI, Bedrock, Azure OpenAI, OpenAI-compatible
hosts and local runtimes (Ollama, LM Studio, llama.cpp, vLLM) behind one request and response
model, without giving up the provider features that make each one worth using. Use it two ways:

- **As a library.** Add `connectllm` to your Rust application. Calls go straight from your
  process to the provider: no sidecar, no extra hop.
- **As a gateway.** Run `connectllm serve` and point any OpenAI, Anthropic or Gemini SDK at it.
  It translates between those APIs and any configured backend, and adds virtual keys, budgets,
  PII routing, metrics, traces and a tamper-evident spend ledger.

```rust,no_run
use connectllm::prelude::*;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), LlmError> {
    let signer = Arc::new(BearerAuthSigner::from_env(
        "OPENAI_API_KEY",
        TrustedHostPolicy::https_hosts(["api.openai.com"]),
    )?);
    let client = Client::builder()
        .with_openai_responses("openai", "https://api.openai.com/v1", signer)?
        .build();

    let ctx = CallContext::pinned("openai", "gpt-5.4-mini");
    let req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("Hello!")]);
    println!("{}", client.chat(&ctx, req).await?.text());
    Ok(())
}
```

---

[Provider matrix and test evidence](https://github.com/Epistates/connectllm/blob/main/docs/support.md#protocol-coverage-and-evidence) · [Five-minute examples and migrations](https://github.com/Epistates/connectllm/blob/main/docs/adoption.md) · [Measured performance](#loopback-benchmarks)

## Why ConnectLLM

- **Preserve provider state.** The shared message format carries encrypted reasoning,
  thinking signatures, redacted thinking, tool-call IDs, cache breakpoints, compaction and
  logprobs, so multi-turn conversations replay correctly on the provider that produced them. When
  a request can't be expressed on the target, it fails under `Strict` instead of silently
  dropping a field. In the gateway, `require_native_chat` refuses any chat that needs translation.
- **Accounting you can bill from.** `input_tokens` is total input (uncached, cache reads and
  cache writes) and `output_tokens` is total output (visible and reasoning). Costs are
  fixed-point microdollars. The built-in catalog models long-context tiers, cache-write TTLs,
  service tiers, regional multipliers and announced price changes.
  [Attempt accounting](https://github.com/Epistates/connectllm/blob/main/docs/attempt-accounting.md)
  reserves funds before each dispatch and reports usage even after cancellation, failover or a
  dropped stream.
- **Streams that end correctly.** Every stream ends with exactly one `MessageEnd` or one error.
  Provider error frames become typed errors. A truncated stream is an error, never a fake `Stop`.
- **Credentials that stay where they belong.** TLS is `rustls`; OpenSSL is never linked. Each
  signer only signs for the hosts its policy allows, redirects are never followed, and secrets
  are redacted from `Debug`, errors and logs. The AWS, GCP and Azure credential chains (SSO, STS,
  IRSA, IMDSv2, ADC, workload identity federation, Entra) are built in, without the cloud SDKs.
- **Local-first routing.** `route:local-first`, `route:fastest`, `route:cheapest`, `route:zdr`
  and `route:cache-sticky` pick among endpoints using live latency and error averages and catalog
  prices. A PII policy can pin requests that contain secrets or personal data to local or
  zero-data-retention endpoints.
- **Pay only for what you build.** Each provider and heavy subsystem is a cargo feature. An
  OpenAI-only build compiles no cloud credential chains, batch or local-runtime code.

### When to use ConnectLLM or Rig

Choose ConnectLLM when your application needs model transport, local and cloud routing,
provider state and per-attempt accounting. If you need an agent framework for planning,
retrieval or tool execution, keep that layer in your application or use a framework such as
Rig. You can compose the two at the model boundary. Assign retries to one layer and check
that your conversion preserves tool IDs and signed reasoning. See the
[migration checklist](https://github.com/Epistates/connectllm/blob/main/docs/adoption.md#migration-checklist).

## Supported Providers

Start with the [tested support matrix](https://github.com/Epistates/connectllm/blob/main/docs/support.md#protocol-coverage-and-evidence).
It links to fixtures for parallel tool calls, thinking signatures, cache TTLs, batch and
stream termination. Each row separates offline evidence from opt-in live smoke tests.

| Provider | Feature | Highlights |
| :--- | :--- | :--- |
| OpenAI (Responses and Chat Completions) | `openai` | Reasoning, hosted tools, structured output, embeddings, batch, background responses |
| Azure OpenAI (v1 and dated APIs) | `openai` | API key or Entra ID (`azure-auth`) |
| xAI, Groq, DeepSeek, Together, Fireworks | `openai` | Presets on `Provider`; any OpenAI-compatible host via `Provider::openai_compatible` |
| Anthropic Messages | `anthropic` | Thinking and signatures, prompt caching, server tools, MCP toolsets, context management |
| Google Gemini (`generateContent`) | `gemini` | Thought signatures, long-output continuation, Search, URL context, code execution |
| Google Gemini Interactions API | `gemini-interactions` | Stored-interaction chaining, background interactions |
| Google Vertex AI | `vertex` | ADC, service accounts, workload identity, Flex and Priority PayGo, multi-region |
| AWS Bedrock (Converse, and InvokeModel for Claude) | `bedrock` | SigV4 or API keys, inference profiles, cache points, embeddings, rerank |
| Ollama, LM Studio, llama.cpp, vLLM | `local` | Model discovery, load and unload, context, VRAM and queue telemetry |
| Cohere, Jina, Voyage, vLLM, TEI rerank | always | `with_rerank` |
| Your own backend | always | Implement `ChatModel` and friends, or a `ProviderPlugin` |

The [support matrix](https://github.com/Epistates/connectllm/blob/main/docs/support.md) lists
the guards and limits of every operation and provider, and
[providers and credentials](https://github.com/Epistates/connectllm/blob/main/docs/providers-and-auth.md)
covers setup for each.

---

## Library Quick Start

```toml
[dependencies]
connectllm = "0.4"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
futures-util = "0.3"  # for StreamExt when streaming
```

The default features are `openai`, `anthropic`, `gemini` and `local`. To build only what you use:

```toml
[dependencies]
connectllm = { version = "0.4", default-features = false, features = ["openai"] }
```

### Chat

```rust,no_run
use connectllm::prelude::*;
use std::sync::Arc;

async fn chat() -> Result<(), LlmError> {
    let signer = Arc::new(BearerAuthSigner::from_env(
        "OPENAI_API_KEY",
        TrustedHostPolicy::https_hosts(["api.openai.com"]),
    )?);
    let client = Client::builder()
        .with_openai_responses("openai", "https://api.openai.com/v1", signer)?
        .build();

    let ctx = CallContext::pinned("openai", "gpt-5.4-mini").with_cancel(CancellationToken::new());
    let req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("Hello!")])
        .with_system("Be concise.")
        .with_max_output_tokens(256);

    let resp = client.chat(&ctx, req).await?;
    println!("{}", resp.text());
    Ok(())
}
```

### Streaming

```rust,no_run
use connectllm::prelude::*;
use futures_util::StreamExt;

async fn stream(client: &Client) -> Result<ChatResponse, LlmError> {
    let ctx = CallContext::pinned("openai", "gpt-5.4-mini");
    let req = ChatRequest::new("gpt-5.4-mini", vec![Message::user("Write a haiku about latency.")]);

    let mut events = client.chat_stream(&ctx, req).await?;
    let mut acc = StreamAccumulator::new();
    while let Some(event) = events.next().await {
        let event = event?;
        if let StreamEvent::TextDelta { text, .. } = &event {
            print!("{text}");
        }
        acc.push(&event);
    }
    acc.try_finish()
}
```

### Local-First Routing with a Hosted Fallback

```rust,no_run
use connectllm::prelude::*;

async fn local_first() -> Result<ChatResponse, LlmError> {
    let client = Client::builder()
        .with_ollama("local", "http://127.0.0.1:11434")?
        .with_provider("groq", Provider::GROQ, std::env::var("GROQ_API_KEY").unwrap_or_default())?
        .with_pii_policy(PiiPolicy::PinToLocalOrZdr)
        .build();

    let ctx = CallContext::smart(SmartStrategy::LocalFirst)
        .with_fallback_chain(vec![
            ("local".into(), "llama3.2".into()),
            ("groq".into(), "llama-3.3-70b-versatile".into()),
        ]);
    let req = ChatRequest::new("route:local-first", vec![Message::user("Summarize the metrics.")]);
    client.chat(&ctx, req).await
}
```

`connectllm::prelude` holds what a typical application needs. Everything else has one path:
types and traits at the root of `connectllm::core`, the client at the root of
`connectllm::engine`, and each subsystem in its own module (`connectllm::engine::interceptor`,
`::protocols`, `::cloud_auth`, …). Middleware, retries, budgets, concurrency limits and VCR
record and replay are interceptors on the chat pipeline.

Runnable examples live in
[`crates/connectllm/examples`](https://github.com/Epistates/connectllm/tree/main/crates/connectllm/examples):

```sh
OPENAI_API_KEY=sk-... cargo run -p connectllm --example sdk_chat
OPENAI_API_KEY=sk-... cargo run -p connectllm --example sdk_stream
OLLAMA_URL=http://127.0.0.1:11434 cargo run -p connectllm --example local_models
cargo run -p connectllm --example attempt_ledger -- attempts.db
```

---

## Gateway Quick Start

Install the CLI:

```sh
cargo install connectllm-cli --locked --version 0.4.2
```

Write a minimal `connectllm.toml`:

```toml
bind = "127.0.0.1:8080"
ledger_path = ".connectllm/ledger.db"

[[endpoints]]
id = "openai"
protocol = "open_responses"
base_url = "https://api.openai.com/v1"
auth_env = "OPENAI_API_KEY"
allowed_hosts = ["api.openai.com"]
```

Run it, then call it with any OpenAI, Anthropic or Gemini client:

```sh
OPENAI_API_KEY=sk-... connectllm serve --config connectllm.toml

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Without virtual keys the gateway binds and answers only on loopback. To serve other hosts,
generate keys with `connectllm keygen --id app-prod` and add the printed `[[virtual_keys]]` block,
where you can also set budgets, rate limits, concurrency caps and local-only or ZDR-only policy.
[`connectllm.example.toml`](https://github.com/Epistates/connectllm/blob/main/connectllm.example.toml)
documents every setting, and the
[gateway guide](https://github.com/Epistates/connectllm/blob/main/docs/gateway.md) covers
deployment, translation, pass-through, metering and the ledger.

| Route | API |
| :--- | :--- |
| `POST /v1/responses`, `/v1/responses/input_tokens` | OpenAI Responses |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages |
| `POST /v1beta/models/{model}:{action}` | Gemini `generateContent`, `streamGenerateContent`, `countTokens`, `embedContent` |
| `POST /v1/embeddings`, `/v1/rerank` | Embeddings and rerank |
| `GET /v1/models`, `/metrics`, `/v1/admin/ledger`, `/healthz`, `/readyz` | Models, Prometheus metrics, ledger, probes |

When a request's API matches a single endpoint's and needs no model rewrite, the gateway passes
it through natively; key checks, budgets, PII policy and metering still apply. Traces export
over OTLP with GenAI semantic attributes. The SQLite ledger chains every event with
HMAC-SHA256 and stores token counts and costs, never prompts or completions.

The `connectllm` binary also inspects models and the catalog, and manages VCR cassettes and the
ledger:

```sh
connectllm models --catalog                                         # built-in catalog and prices
connectllm models --local-url http://127.0.0.1:11434 --kind ollama  # loaded models, VRAM, queue
connectllm ledger verify --db .connectllm/ledger.db                 # check the HMAC chain; also summary, pending
connectllm conformance                                              # offline self-checks
```

---

## Loopback benchmarks

Baseline from 19 December 2026, before the new cache defaults and provider tooling. On a 16-logical-CPU ARM64 Mac running macOS 27.2.1
and Rust 1.100.1, we sent 1,000 requests per path in each of five rounds at concurrency four.
The loopback Chat fixture returns one short answer immediately for a 64-byte prompt.
Both gateway paths use a SQLite ledger. Re-encoding goes through the shared model with
native relay disabled. All latency columns are in **microseconds**.

| Workload | Path | First p50 | End p50 | Δ p50 | End p95 | End p99 | Req/s | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unary | Direct reqwest | 156 | 156 | +0 | 378 | 521 | 21,653 | 9.11 |
| Unary | Engine, OpenAI only | 164 | 164 | +8 | 357 | 477 | 20,891 | 10.55 |
| Unary | Engine, all features | 160 | 160 | +4 | 345 | 468 | 21,506 | 10.73 |
| Unary | Gateway, native | 271 | 271 | +115 | 457 | 1748 | 13,407 | 18.00 |
| Unary | Gateway, re-encoded | 277 | 277 | +121 | 580 | 3572 | 10,993 | 18.94 |
| Stream | Direct reqwest | 167 | 169 | +0 | 436 | 639 | 19,416 | 9.16 |
| Stream | Engine, OpenAI only | 176 | 179 | +10 | 390 | 510 | 19,135 | 10.66 |
| Stream | Engine, all features | 175 | 178 | +9 | 390 | 537 | 19,325 | 10.89 |
| Stream | Gateway, native | 147 | 287 | +118 | 431 | 1785 | 12,364 | 18.08 |
| Stream | Gateway, re-encoded | 186 | 317 | +148 | 718 | 5699 | 11,654 | 19.14 |

Δ subtracts the direct HTTP median for the same workload. The direct median varied across runs.
See the raw data for both measurements. First measures content for streams and completion for unary requests.
Peak RSS covers the client for embedded tests and the server alone for gateway tests.
The fixture and scheduling affect throughput. These figures describe one workload and
cannot establish a ranking against other projects.

| Locked release build | Engine archive (.rlib) | Linked benchmark client | Gateway CLI |
| --- | ---: | ---: | ---: |
| OpenAI only | 7.35 MiB | 9.11 MiB | — |
| All engine features | 22.11 MiB | 10.65 MiB | — |
| Default CLI | — | — | 21.30 MiB |

Run `python3 benchmarks/run.py --concurrency 4` from the checkout.
[Method, raw samples and delayed 16 KiB workload](https://github.com/Epistates/connectllm/tree/main/benchmarks).
An engine archive includes Rust metadata and excludes dependencies. Linked sizes depend on which APIs you use.

## Cargo Features

| Feature | Adds |
| :--- | :--- |
| `openai` *(default)* | OpenAI Responses and Chat Completions, Azure OpenAI with an API key, and the OpenAI-compatible `Provider` presets |
| `anthropic` *(default)* | Anthropic Messages |
| `gemini` *(default)* | Google Gemini (AI Studio) |
| `local` *(default)* | Ollama, LM Studio, llama.cpp and vLLM lifecycles and discovery |
| `gemini-interactions` | The Gemini Interactions API (turns on `gemini`) |
| `vertex` | Google Vertex AI (turns on `gemini` and `gcp-auth`) |
| `bedrock` | AWS Bedrock Converse and Claude InvokeModel, embeddings and rerank (turns on `aws-auth` and `anthropic`) |
| `aws-auth` | AWS SigV4 and the AWS credential chain (env, profiles, SSO, STS, IMDS, containers, `credential_process`) |
| `gcp-auth` | GCP Application Default Credentials, service accounts, workload and workforce identity |
| `azure-auth` | Entra ID tokens: client secret, workload identity, and managed identity (including Azure Arc and Service Fabric) |
| `batch` | Provider batch APIs, the local batch spool, and the S3 and GCS blob stagers |
| `hf-cache` | The Hugging Face hub cache scanner |
| `vcr` | VCR cassette record and replay |
| `tower` | `TowerChatService`, the client as a `tower::Service` |

Interceptors, routing, the catalog, PII scanning, schema-aligned parsing, the rerank adapter and
in-process adapters are always built.

The SDK automatically chooses supported prompt hints and keeps repeated prefixes on equally ranked replicas when possible. The gateway and CLI include the `response-cache` feature by default. **Storing completed responses is off by default.** Choose per-request consent or automatic reuse for specific deployment revisions. See [cache settings, accounting and privacy](https://github.com/Epistates/connectllm/blob/main/docs/gateway.md#prompt-caching-and-replica-affinity).

For shared results across gateway instances, build the CLI with `--features redis-cache`. [Redis and Valkey configuration](https://github.com/Epistates/connectllm/blob/main/docs/gateway.md#shared-redis-and-valkey-storage) uses the MIT-licensed [Fred client](https://docs.rs/crate/fred/10.1.0). Default builds omit it.

## Add a provider

Run `connectllm provider list` to find a compatible protocol. For a compatible endpoint, start with a [sample manifest](https://github.com/Epistates/connectllm/tree/main/providers) and run `connectllm provider check providers/loopback`. For a new protocol, scaffold a Rust plugin and run its offline contract tests.

```sh
# With connectllm-cli 0.4.2 installed
connectllm provider init acme
connectllm provider check acme --test
```

Only run `--test` on trusted projects. [Provider development guide](https://github.com/Epistates/connectllm/blob/main/docs/provider-development.md)

## Crates

| Crate | Purpose |
| :--- | :--- |
| [`connectllm`](https://crates.io/crates/connectllm) | The library to depend on: re-exports `core` and `engine`, adds `prelude`, forwards the features |
| [`connectllm-core`](https://crates.io/crates/connectllm-core) | Provider-neutral types, errors and model traits. No HTTP client or async runtime |
| [`connectllm-engine`](https://crates.io/crates/connectllm-engine) | `Client`, the interceptor pipeline, transport, protocol adapters, cloud credentials, catalog and routing |
| [`connectllm-gateway`](https://crates.io/crates/connectllm-gateway) | The HTTP gateway, embeddable in your own server |
| [`connectllm-cli`](https://crates.io/crates/connectllm-cli) | The `connectllm` binary |
| [`connectllm-provider-kit`](https://crates.io/crates/connectllm-provider-kit) | Adapter helpers for standalone Rust plugins |
| [`connectllm-conformance`](https://crates.io/crates/connectllm-conformance) | Loopback fixtures and contract checks for provider authors |

All seven crates share one version. The minimum supported Rust version is 1.89 (edition 2024).

---

## Documentation

- [API reference on docs.rs](https://docs.rs/connectllm)
- [Architecture](https://github.com/Epistates/connectllm/blob/main/docs/architecture.md)
- [Providers, cloud credentials and local runtimes](https://github.com/Epistates/connectllm/blob/main/docs/providers-and-auth.md)
- [Support matrix](https://github.com/Epistates/connectllm/blob/main/docs/support.md)
- [Attempt accounting](https://github.com/Epistates/connectllm/blob/main/docs/attempt-accounting.md)
- [Gateway deployment and operations](https://github.com/Epistates/connectllm/blob/main/docs/gateway.md)
- [Changelog](https://github.com/Epistates/connectllm/blob/main/CHANGELOG.md)

## Status

The [proposed 1.0 release criteria](https://github.com/Epistates/connectllm/blob/main/docs/adoption.md#stabilization-criteria-for-10)
cover API stability, migration, protocol evidence, billing and performance.

ConnectLLM is at 0.4.2. The API may change between minor versions before 1.0, and every change is
recorded in the changelog. The test suite runs offline against recorded provider fixtures,
loopback servers and SQLite; live round trips against each provider are opt-in smoke tests
(`cargo test -p connectllm-engine --all-features --test live_smoke -- --ignored`), each skipped
when its credentials are unset. Gateway rate and spend limits are enforced per process.

## Contributing

Issues and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/Epistates/connectllm/blob/main/CONTRIBUTING.md) for the
crate layering rules and the checks to run. Report security issues privately as described in
[SECURITY.md](https://github.com/Epistates/connectllm/blob/main/SECURITY.md).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/Epistates/connectllm/blob/main/LICENSE-APACHE)
or [MIT License](https://github.com/Epistates/connectllm/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
