# Adopting ConnectLLM

These instructions cover the development checkout. Features added since 0.2.1 require a source build.

## Five-minute Rust path

With a running Ollama instance and an installed model, run the [local accounting example](../crates/connectllm/examples/local_accounting.rs) from the workspace.

```sh
OLLAMA_MODEL=llama3.2 cargo run --locked -p connectllm --example local_accounting
```

It previews targets, sends one short request and prints the settled and reserved microdollars. Local inference is free for provider billing. The shared in-process guard caps estimated spend at $0.10 across calls in this process. To permit a hosted fallback, supply `OPENAI_API_KEY` through your environment and explicitly set `CONNECTLLM_ALLOW_CLOUD=1`. Local-first can send an ordinary prompt to the cloud when local capacity is unavailable. Require local placement to prohibit this. Pattern-based PII checks cannot identify every sensitive prompt.

Use `Client::explain_chat` to inspect eligible targets, protocols, price sources, reservation amounts and recent timing before dispatch. Inspection can refresh inventory. It skips custom interceptors, beta validation, budget admission and occasional exploration of unmeasured routes. A preview is advisory. Verify the actual response metadata and, for durable accounting, consume the [attempt receipts](attempt-accounting.md).

| Goal | SDK SmartStrategy | Concrete model suffix |
| --- | --- | --- |
| Prefer a loaded, available runtime with generation headroom | LocalFirst | Use the strategy. `:local` instead requires local placement |
| Minimize first-token latency with an error penalty | FirstToken | `:ttft` |
| Estimate completion using effective tokens per second, floored at TTFT | Completion | `:completion` |
| Use the existing 50-token latency score | Fastest | `:nitro` |
| Compare blended base rates | Cheapest | `:floor` |
| Estimate cost from input, mode, region, cache history and output allowance | EstimatedCost | `:estimate` |
| Keep stable affinity as candidates change | CacheSticky | `:sticky` with a prompt cache key |

Completion and EstimatedCost substitute 512 output tokens when the request gives no allowance. They are heuristics. Input forecasting assumes roughly four text bytes per token. EstimatedCost uses a route's historical cache fraction only for requests with an affinity key. The budget quote stays conservative. A bare `route:estimated-cost` needs an explicit SDK fallback chain identifying real models. Gateway users should give a concrete model. A configured default endpoint or an explicit endpoint header pins selection. Suffix rewriting requires translation and conflicts with native-only mode.

## Five-minute gateway path

Use a running Ollama with a loaded model. Save the following as `local.toml` in the workspace root. Keep the generated ledger and its key private. For a deployed service, configure a [separate ledger key](gateway.md#audit-ledger).

```toml
bind = "127.0.0.1:8080"
ledger_path = ".connectllm/local.db"
default_endpoint = "local"

[[endpoints]]
id = "local"
protocol = "ollama_native"
local = true
billable = false
allowed_hosts = ["127.0.0.1"]
base_url = "http://127.0.0.1:11434"
```

```sh
mkdir -p .connectllm
cargo run --locked -p connectllm-cli -- serve --config local.toml
```

From another terminal, verify readiness and try each dialect. Substitute the model your runtime serves.

```sh
base=http://127.0.0.1:8080
curl -fsS "$base/readyz"
curl -fsS "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2","messages":[{"role":"user","content":"Say hello"}]}'
curl -fsS "$base/v1/messages" -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2","max_tokens":32,"messages":[{"role":"user","content":"Say hello"}]}'
curl -fsS "$base/v1beta/models/llama3.2:generateContent" -H 'Content-Type: application/json' \
  -d '{"contents":[{"role":"user","parts":[{"text":"Say hello"}]}]}'
```

For an existing SDK, point OpenAI's base URL at `http://127.0.0.1:8080/v1`. For Anthropic or Gemini set the host to `http://127.0.0.1:8080` and let the SDK add its version prefix. Verify the resulting URLs above. Use a placeholder if the SDK insists on a key in loopback-only mode. For an authenticated gateway use the gateway virtual key in the appropriate [header](gateway.md#authentication-and-keyless-mode). Keep provider credentials on the server. Gemini clients must send the key in a header. Validate streaming, tool calls and follow-up turns before switching traffic.

## Migration checklist

| Starting point | First change | Verify before cutover |
| --- | --- | --- |
| Raw reqwest | Replace one provider POST with a pinned Client call. Keep the original fixture. | Compare model, finish reason, usage, tool IDs, first content, timeout and cancellation. Keep raw operations explicit. |
| Rig | Keep agent orchestration, tool execution and retrieval in the application. Map its messages to ordered blocks at the model boundary. | Preserve opaque state on the return path. Assign retries and billing to a single layer. There is no bundled Rig adapter. |
| LiteLLM | Move one deployment to an endpoint ID, keep the wire dialect and start pinned. Allocate fresh virtual keys and translate model allowlists explicitly. | Compare remaining spend and rolling rate windows. Redis state, team policies, aliases and dashboards are separate migration work. |
| Bifrost or another gateway | Start with one endpoint and native pass-through. Replace the gateway URL and keys for a small test tenant. | Compare header forwarding, timeouts, tools, SSE termination, audit status and usage. Inventory plugins and realtime requirements before retiring the old service. |

Keep a short rollback window. Use recorded fixtures to compare two stacks without paying twice or replaying side effects. Reconcile the two ledgers before changing a tenant's remaining allowance.

## Stabilization criteria for 1.0

These are proposed release gates. There is no committed release date.

1. Freeze documented SDK types, feature behavior, default policy, error dispositions, cancellation and stream terminal semantics. Specify additive evolution and deprecation rules for non-exhaustive enums.
2. Publish tested compatibility guarantees for the gateway dialects, ledger schema migrations, catalog snapshots and configuration. Include backup, interrupted upgrade and restore exercises for every supported prior schema.
3. Require the offline matrix, feature tests, MSRV, package checks and recovery tests to pass. Publish dated opt-in live results separately from fixture evidence. Decide which adapters remain experimental.
4. Establish repeatable latency, memory and size envelopes on fixed hardware for each supported profile. Require billing parity across unary, streaming, cancellation, retry and background work. Document single-writer deployment limits as part of the contract.
