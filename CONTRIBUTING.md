# Contributing to ConnectLLM

For a new provider, start with the [provider development guide](docs/provider-development.md) and the [community directory](providers/README.md).

## Workspace Architecture & Rules

Maintain strict crate layering across all contributions:

1. `connectllm-core` — No HTTP client, TLS stack, async runtime or database dependency.
2. `connectllm-engine` — Execution engine and protocol adapters; must never depend on `axum`, `rusqlite`, or `clap`.
3. `connectllm-gateway` & `connectllm-cli` — HTTP server, SQLite audit ledger, and CLI binaries.
4. `connectllm` — Thin SDK facade and `prelude`.

Additional constraints:
- **No OpenSSL / native-tls**: TLS is `rustls` with the `aws-lc-rs` provider. `cargo deny check` enforces the ban.
- **No `unsafe`**: every crate root has `#![forbid(unsafe_code)]`.
- **Cargo features**: providers and heavy subsystems are engine features mirrored by the facade. Features must stay additive: turning one on never changes a signature. CI checks each feature on its own.
- **Public API**: every public item has one path and documentation (`missing_docs` and `unreachable_pub` are workspace lints). Enums and structs that can grow are `#[non_exhaustive]`.
- **Maintained crates first**: crypto, time, XML, PEM and percent-encoding come from maintained crates; don't hand-roll them.
- **No dynamic script eval**: Protocol adapters and schemas must be deterministic Rust.
- **Total-Input Semantics**: Normalize provider usage so `Usage.input_tokens = uncached + cached_input_tokens + cache_write_tokens`.
- **Offline Tests**: Standard unit/integration tests must run completely offline without network access (`#[ignore]` is reserved for `tests/live_smoke.rs`).

## Running Checks Before Opening a PR

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
RUSTFLAGS="-D warnings" cargo hack check --workspace --each-feature --no-dev-deps
cargo deny check
cargo run -p connectllm-cli -- conformance
```

The MSRV is 1.89; CI checks it with `cargo +1.89 check --workspace --all-features --locked`.

## Publishing to crates.io (Maintainers)

Releases are published by CI when a version tag is pushed. See [RELEASING.md](RELEASING.md) for the steps and the one-time crates.io settings.
