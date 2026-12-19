"""Recompute loopback results from raw samples and optionally check the published tables."""
import argparse
import gzip
import json
from pathlib import Path

from run import ROOT, summary

NAMES = {
    "direct": "Direct reqwest",
    "openai": "Engine, OpenAI only",
    "all": "Engine, all features",
    "native": "Gateway, native",
    "translated": "Gateway, re-encoded",
}


def table(data):
    config = data["config"]
    yield "| Workload | Path | First p50 | End p50 | Δ p50 | End p95 | End p99 | Req/s | Peak MiB |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for kind in ("unary", "stream"):
        for mode, name in NAMES.items():
            label = f"{kind}_{mode}"
            runs = data["runs"][label]
            if len(runs) != config["rounds"] or any(len(r["samples_us"]) != config["calls"] for r in runs):
                raise ValueError(f"Incomplete run for {label}")
            stats = summary(runs)
            if mode == "direct":
                baseline = stats["p50_us"]
            stats["added_p50_us"] = stats["p50_us"] - baseline
            if stats != data["summary"][label]:
                raise ValueError(f"Summary does not match samples for {label}")
            yield (f"| {kind.capitalize()} | {name} | {stats['first_us']} | {stats['p50_us']} | "
                   f"{stats['added_p50_us']:+d} | {stats['p95_us']} | {stats['p99_us']} | "
                   f"{stats['rps']:,} | {stats['rss_kib']/1024:.2f} |")


def sizes(data):
    mib = {k: f"{v / (1 << 20):.2f} MiB" for k, v in data["sizes"].items()}
    if not data["config"]["skip_build"]:
        yield "| Locked release build | Engine archive (.rlib) | Linked benchmark client | Gateway CLI |"
        yield "| --- | ---: | ---: | ---: |"
        yield f"| OpenAI only | {mib['openai_rlib_bytes']} | {mib['openai_bytes']} | — |"
        yield f"| All engine features | {mib['all_rlib_bytes']} | {mib['all_bytes']} | — |"
        yield f"| Default CLI | — | — | {mib['connectllm_bytes']} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--check-readme", action="store_true")
    args = parser.parse_args()
    path = args.samples
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        data = json.load(f)
    config = data["config"]
    print(f"### {config['bytes']} bytes at concurrency {config['concurrency']} with {config['delay_ms']} ms delay")
    print("\nLatency in microseconds and resident memory in MiB.\n")
    for render in [table, sizes]:
        block = "\n".join(render(data))
        if args.check_readme and (not block or block not in (ROOT / "README.md").read_text()):
            raise SystemExit("README tables differ from measured results")
        print(block, end="\n\n")


if __name__ == "__main__":
    main()
