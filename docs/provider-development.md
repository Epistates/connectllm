# Adding a provider

## Existing protocol

A service that already speaks a supported protocol can use a gateway configuration directly. Start with [the loopback manifest](../providers/loopback/provider.toml). Replace the sample URL, model ID, limits and prices. Set `auth_env` to the name of the credential variable when needed.

```sh
connectllm provider list
connectllm provider check providers/loopback
connectllm serve --config providers/loopback/provider.toml
```

The check parses configuration, validates transport settings and checks protocol names and base URLs offline. It cannot verify credentials, reachability, pricing accuracy or server behavior. The example expects a service at port 8081. Configure gateway authentication before exposing a listener.

Declaring models is optional. A declaration limits the endpoint to those IDs and supplies its model listing without live discovery. Choose new, globally unique IDs understood by your upstream. Existing catalog IDs, aliases and virtual routes cannot be replaced. Registration checks collisions. Omit the model table to use ordinary catalog resolution. Rates are microdollars per million tokens. Missing pricing does not establish that a model is free.

Set positive `context_window` and `max_output_tokens`. Boolean declarations default to false. Chat admission checks `streaming`, `tools`, `structured_output` for JSON schemas and the requested output limit. `prompt_caching` permits compatible generated hints. `embeddings` describes support. Declaring a capability cannot add a missing wire implementation.

## New adapter or custom behavior

From the source checkout, build a standalone project against local crates. With the released CLI and matching crates on crates.io, use `connectllm provider init acme` without `--workspace`.

```sh
cargo build --locked -p connectllm-cli
root="$PWD"
cli="${CARGO_TARGET_DIR:-$root/target}/debug/connectllm"
"$cli" provider init acme --workspace "$root"
"$cli" provider check acme --test
```

The generator creates `connectllm-provider-acme/` with a Rust plugin, a separate compatible gateway configuration, fixtures and tests. It refuses to overwrite an existing directory. Omitting `--workspace` selects registry packages at the CLI version. The check alone reads configuration. **Use --test only for trusted code.** It runs Cargo, which can fetch dependencies and execute build scripts. The tests themselves use a loopback fixture.

1. Replace the starter adapter with your implementation of `ChatModel`. Use the shared transport and signer. The [provider kit](../crates/connectllm-provider-kit/src/lib.rs) exports capability checks, SSE decoding and usage helpers. Disable its default features to omit the OpenAI adapter.
2. Replace the sample responses with sanitized fixtures. The [conformance crate](../crates/connectllm-conformance/src/lib.rs) is a dev dependency. Check unary usage, fragmented streaming tool arguments, interruption, cancellation and retry behavior. Include tests for any additional operations you claim.
3. Register the plugin with `Client::builder().with_plugin("production", &plugin)?` or `ProviderRegistry::with_builtins().with_plugin(plugin)?`. Return an endpoint with the requested ID. For the embedded gateway use the plugin name as the protocol and omit URL, host and auth settings owned by the plugin. Call `apply_endpoints` with that registry. Use `EndpointFactory` when settings vary per deployment.
4. Run the contract tests in your CI and contribute an entry to the [community directory](../providers/README.md).

The stock CLI only knows its compiled protocols. A new Rust protocol requires an embedded registry or custom binary. Rust plugins run with the host's privileges. For untrusted extensions, run the adapter as a separately isolated service with scoped credentials and expose a compatible HTTP endpoint. This keeps the gateway free of a dynamic loader and avoids promising isolation for native code.
