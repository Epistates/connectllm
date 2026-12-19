"""Offline OpenAI Chat benchmark. Python 3.10+, Rust, Unix wait4. Never contacts a hosted model."""
import argparse
import contextlib
import json
import os
import platform
import secrets
import shutil
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
MODEL = "gpt-5.4-mini"
ROOT = Path(__file__).resolve().parents[1]


class Provider(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        msg = dict(role="assistant", content="hello")
        data = dict(id="chatcmpl-1", model=MODEL, created=1)
        usage = dict(prompt_tokens=10, completion_tokens=1, total_tokens=11)
        if req.get("stream"):
            data["object"] = "chat.completion.chunk"
            parts = [
                dict(**data, choices=[dict(index=0, delta=msg, finish_reason=None)]),
                dict(**data, choices=[dict(index=0, delta={}, finish_reason="stop")]),
                dict(**data, choices=[], usage=usage),
            ]
            payload = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
            mime = "text/event-stream"
        else:
            payload = json.dumps(dict(**data, object="chat.completion", usage=usage,
                                      choices=[dict(index=0, message=msg, finish_reason="stop")]))
            mime = "application/json"
        time.sleep(self.server.delay)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload.encode())


def reap(proc):
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    if proc.returncode:
        raise RuntimeError(f"benchmark child exited with {proc.returncode}")
    proc.cpu_ms = round(1000 * (usage.ru_utime + usage.ru_stime), 2)
    return round(usage.ru_maxrss / (1024 if platform.system() == "Darwin" else 1))


@contextlib.contextmanager
def gateway(binary, upstream, native):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as temp:
        Path(temp, "bench.toml").write_text(f"""
bind = "{HOST}:{port}"
ledger_path = "bench.db"
default_endpoint = "mock"
enable_passthrough = {str(native).lower()}
[[endpoints]]
id = "mock"
protocol = "openai_chat"
base_url = "http://{HOST}:{upstream}/v1"
billable = true
""")
        env = {"CONNECTLLM_LEDGER_KEY": secrets.token_hex(32), "RUST_LOG": "error"}
        proc = subprocess.Popen([binary, "serve", "--config", "bench.toml"], cwd=temp, env=env)
        try:
            for _ in range(250):
                if proc.poll() is not None:
                    raise RuntimeError("gateway stopped")
                try:
                    with contextlib.closing(HTTPConnection(HOST, port, timeout=2)) as c:
                        c.request("GET", "/readyz")
                        if c.getresponse().status == 200:
                            break
                except ConnectionRefusedError:
                    pass
                time.sleep(.02)
            else:
                raise RuntimeError("readiness timeout")
            yield proc, port
        finally:
            proc.terminate()
            if proc.returncode is None:
                proc.rss = reap(proc)


def build(target):
    base = ["cargo", "build", "--locked", "--release", "--message-format=json"]
    artifacts = {}
    for name, opts in [
        ("openai", ["--no-default-features", "--features", "openai"]),
        ("all", ["--all-features"]),
    ]:
        cmd = base + ["-p", "connectllm-engine", "--example", "loopback_bench"] + opts
        for line in subprocess.check_output(cmd, text=True).splitlines():
            event = json.loads(line)
            if event.get("target", {}).get("name") == "connectllm_engine":
                for path in event.get("filenames", []):
                    if path.endswith(".rlib"):
                        artifacts[name + "_rlib_bytes"] = Path(path).stat().st_size
        (target / "connectllm-bench").mkdir(exist_ok=True)
        shutil.copy2(target / "release/examples/loopback_bench", target / "connectllm-bench" / name)
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "connectllm-cli"], check=True)
    return artifacts


def measure(exe, mode, port, args, kind):
    command = [exe, mode, str(port), str(args.calls), str(args.concurrency), kind, str(args.bytes)]
    with tempfile.TemporaryFile() as output:
        proc = subprocess.Popen(command, stdout=output)
        rss = reap(proc)
        output.seek(0)
        result = json.load(output)
    result["peak_rss_kib"] = rss
    result["cpu_ms"] = proc.cpu_ms
    return result


def summary(runs):
    first, total = (sorted(pair[i] for run in runs for pair in run["samples_us"]) for i in range(2))
    def pct(data, q):
        return data[(len(data)*q-1)//100]
    return dict(rps=round(statistics.median(r["rps"] for r in runs)),
                first_us=pct(first, 50), p50_us=pct(total, 50), p95_us=pct(total, 95),
                p99_us=pct(total, 99), rss_kib=max((r["peak_rss_kib"] or 0 for r in runs)) or None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--bytes", type=int, default=64)
    parser.add_argument("--delay-ms", type=float, default=0)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--out", default="benchmark.json")
    args = parser.parse_args()
    if min(args.calls, args.rounds, args.concurrency, args.bytes) < 1 or args.delay_ms < 0:
        parser.error("expected positive counts and nonnegative delay")
    dest = Path(args.out).resolve()
    os.chdir(ROOT)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve()
    sizes = {} if args.skip_build else build(target)
    cli = target / "release/connectllm"
    clients = target / "connectllm-bench"
    for exe in [clients/"openai", clients/"all", cli]:
        sizes[exe.name + "_bytes"] = exe.stat().st_size
    print(sizes, flush=True)
    config = vars(args).copy()
    del config["out"]
    results = dict(platform=platform.platform(), cpu_count=os.cpu_count(), config=config,
                   rustc=subprocess.check_output(["rustc", "-V"], text=True).strip(),
                   sizes=sizes, runs={}, summary={})
    ThreadingHTTPServer.request_queue_size = 256
    with ThreadingHTTPServer((HOST, 0), Provider) as fixture:
        fixture.delay = args.delay_ms/1000
        threading.Thread(target=fixture.serve_forever, daemon=True).start()
        for kind in ("unary", "stream"):
            modes = ["direct", "openai", "all", "native", "translated"]
            for i in range(args.rounds):
                for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
                    sdk = mode in ("openai", "all")
                    exe = clients/(mode if sdk else "openai")
                    with contextlib.ExitStack() as stack:
                        server, port = None, fixture.server_port
                        if mode in ("native", "translated"):
                            server, port = stack.enter_context(gateway(cli, port, mode == "native"))
                        row = measure(exe, "sdk" if sdk else "http", port, args, kind)
                    if server:
                        row["peak_rss_kib"] = server.rss
                        row["cpu_ms"] = server.cpu_ms
                    results["runs"].setdefault(kind + "_" + mode, []).append(row)
            for mode in modes:
                label = kind + "_" + mode
                stats = summary(results["runs"][label])
                results["summary"][label] = stats
                stats["added_p50_us"] = stats["p50_us"] - results["summary"][kind + "_direct"]["p50_us"]
                print(label, stats, flush=True)
        fixture.shutdown()
    dest.write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
