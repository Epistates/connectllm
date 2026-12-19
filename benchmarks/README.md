# Measuring transport and gateway overhead

Run from the repository root on macOS or Linux with Python 3.10+, Rust and the locked dependencies. No API keys, external model runtimes or competing packages are required. Use a fresh target directory if your usual builds customize the target triple or compiler flags.

```sh
python3 benchmarks/run.py --rounds 5 --calls 1000 --concurrency 4 --out short.json
python3 benchmarks/run.py --skip-build --rounds 5 --calls 250 --concurrency 16 \
  --bytes 16384 --delay-ms 10 --out delayed.json
```

The [short samples](short-macos-arm64.json.gz) and [delayed samples](delayed-macos-arm64.json.gz) were collected on 19 December 2026. Inspect either with `gzip -dc benchmarks/short-macos-arm64.json.gz | python3 -m json.tool | less`. The development checkout used macOS 27.2.1 ARM64, 16 logical CPUs, rustc 1.100.1, workspace release settings, incremental compilation off and Cargo.lock SHA-256 `95f368f46ad323038cceae32431d4fcc56e0bc69690f1294bbbe26e7b24e63b1`. Results vary with hardware, filesystem and scheduler load. The delayed run reuses the short run's binaries.

Verify both published tables with `python3 -B benchmarks/report.py benchmarks/short-macos-arm64.json.gz --check-readme`. The [earlier short run](earlier-short-macos-arm64.json.gz) before the final fallback pricing change had a direct unary median of 231 µs and a native gateway median of 416 µs. The updated run measured 156 µs and 271 µs. The fixture uses no refusal fallback. The change in baseline shows why these measurements cannot establish a speedup between builds. Scheduled CI reports separate results from the runner.

## What each sample includes

* A threaded Python HTTP/1.1 fixture on loopback reads one OpenAI Chat request, waits for the specified delay and writes a fixed answer with synthetic token counts. For streams, text, finish, usage and DONE arrive in one write. This measures stream handling with a fast upstream. It cannot predict repeated token generation delays, backpressure or TLS overhead.
* The [Rust driver](../crates/connectllm-engine/examples/loopback_bench.rs) uses four Tokio worker threads, persistent connections, a closed loop and two warmup requests per concurrency slot. Each mode runs in a fresh process. The order rotates by one position per round. Request timing starts before request construction. HTTP stream timing detects the fixture text in the bytes. Engine timing waits for a decoded text event. The driver consumes the entire response, checks content and requires stream termination. A failed call aborts the run.
* The direct baseline uses reqwest. The pinned SDK client uses either OpenAI alone or all engine features. Both gateway modes use the default CLI build, a fresh SQLite ledger, one billable endpoint, no virtual keys, no budgets, no response cache and no external trace exporter. The native and re-encoded paths use the same Chat dialect on both sides. A cross-provider translation can cost more.
* Each pair in `runs.*[].samples_us` records first content and completion in microseconds. Unary records completion twice. Percentiles use nearest rank over the pooled calls, throughput uses the median of per-round calls per second and added latency subtracts the matching direct median. Deltas include host variation. For the delayed fixture the native gateway added 122 µs at unary p50 and 117 µs at streaming p50. Re-encoding added 269 µs and 125 µs respectively.
* Unix wait4 measures peak resident memory and total user plus system CPU time over the process lifetime, including startup, warmup and shutdown. Gateway rows measure the server process alone. All other rows include the client harness. Peak RSS is the maximum across rounds. The engine archive excludes dependencies. Linked client size includes the driver and only the code retained by the linker. The CLI has its own provider feature set. A `--skip-build` run reports executable sizes only.

## Interpreting comparisons

For a separate comparison with Rig, Respan, LiteLLM or Bifrost, record the exact package, runtime, version, configuration and transport path. Keep embedded SDK and network gateway results separate. Label different runtimes separately. Match the same wire payloads, feature semantics, retry limits, connection pool, durability, telemetry, machine and upstream. Validate usage and terminal events before comparing throughput. Report failures and timeouts alongside latency. No third-party results are included here.

Use `--concurrency 1`, `16` and `128` to explore saturation. Watch the Python fixture and client CPU before drawing conclusions. A production evaluation also needs sustained arrivals, slow readers, provider errors, realistic tools and prompts, cancellation, discovery, storage stalls and durable settlement timing. The [recovery exercise](../scripts/gateway_recovery.py) checks ledger integrity and shutdown behavior separately.
