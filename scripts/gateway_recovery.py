"""Exercise a disposable CLI gateway and SQLite ledger against a loopback SSE fixture."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time


HOST = "127.0.0.1"
CALLS_PER_KEY = 32
TENANTS = 4
MODEL = "gpt-5.4-mini"
in_flight = Event()
release = Event()


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if request["messages"][0]["content"] == "pause":
            in_flight.set()
            release.wait(15)
            return
        assert request["stream_options"]["include_usage"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        frames = [
            {"model": MODEL, "choices": [{"index": 0, "delta": {"content": "hello"}}]},
            {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 500}},
        ]
        for frame in frames:
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def exercise(binary, directory, upstream):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    keys = [secrets.token_hex(32) for _ in range(TENANTS + 1)]
    env = {"CONNECTLLM_LEDGER_KEY": secrets.token_hex(32), "RUST_LOG": "error"}
    config = f"""
bind = "{HOST}:{port}"
ledger_path = "audit.db"
default_endpoint = "mock"
require_native_chat = true
shutdown_drain_secs = 1
[[endpoints]]
id = "mock"
protocol = "openai_chat"
base_url = "http://{HOST}:{upstream}/v1"
billable = true
"""
    for i, key in enumerate(keys):
        config += f"""
[[virtual_keys]]
id = "tenant-{i}"
key_sha256 = "{sha256(key.encode()).hexdigest()}"
max_budget_microdollars = {3000 * CALLS_PER_KEY if i < TENANTS else 3200}
"""
    (directory / "gateway.toml").write_text(config)

    def ledger(action, db="audit.db"):
        return subprocess.check_output(
            [binary, "ledger", action, "--db", db], cwd=directory, env=env, text=True, timeout=15
        )

    def request(tenant, message="hi", expected=200):
        payload = json.dumps({
            "model": MODEL, "stream": True, "max_tokens": 501,
            "messages": [{"role": "user", "content": message}],
        })
        with closing(HTTPConnection(HOST, port, timeout=15)) as conn:
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions", payload, {
                "Content-Type": "application/json", "x-api-key": keys[tenant],
            })
            resp = conn.getresponse()
            first = resp.read(1)
            elapsed = 1000 * (time.monotonic() - start)
            body = first + resp.read()
            assert resp.status == expected, (resp.status, body)
            if expected == 200:
                assert b"hello" in body and b"[DONE]" in body
            return elapsed

    @contextmanager
    def gateway():
        with subprocess.Popen([binary, "serve", "--config", "gateway.toml"],
                              cwd=directory, env=env) as proc:
            try:
                for _ in range(150):
                    assert proc.poll() is None, "gateway exited during startup"
                    try:
                        with closing(HTTPConnection(HOST, port, timeout=2)) as conn:
                            conn.request("GET", "/readyz")
                            if conn.getresponse().status == 200:
                                break
                    except ConnectionRefusedError:
                        pass
                    time.sleep(0.05)
                else:
                    raise RuntimeError("readiness timed out")
                yield proc
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    assert proc.wait(35) == 0, "SIGTERM drain failed"

    with gateway(), ThreadPoolExecutor(TENANTS) as pool:
        samples = sorted(pool.map(request, list(range(TENANTS)) * CALLS_PER_KEY))
        print("First data in ms", {q: round(samples[(len(samples)*q-1)//100], 2)
                                   for q in (50, 95, 99)})
    assert json.loads(ledger("pending")) == []
    assert ledger("summary").count("spent=$0.096000") == TENANTS
    with closing(sqlite3.connect(directory / "audit.db")) as src:
        with closing(sqlite3.connect(directory / "restored.db")) as restored:
            src.backup(restored)
    assert ledger("verify") == ledger("verify", "restored.db")
    assert ledger("summary") == ledger("summary", "restored.db")

    # Compare synthetic invoice totals to the restored, verified snapshot.
    with closing(sqlite3.connect(directory / "restored.db")) as db:
        days = list(db.execute("SELECT date(timestamp_ms/1000,'unixepoch'), count(*) FROM audit_events GROUP BY 1 ORDER BY 1"))
    invoice = directory / "invoice.csv"
    invoice.write_text("utc_day,endpoint,model,microdollars\n" +
                       "".join(f"{day},mock,{MODEL},{n*3000}\n" for day, n in days))
    command = [sys.executable, Path(__file__).resolve().with_name("reconcile_spend.py"),
               "restored.db", invoice, days[0][0], days[-1][0], "--binary", binary]
    assert "match" in subprocess.check_output(command, text=True, cwd=directory, env=env)
    with invoice.open("a") as extra:
        extra.write(f"{days[0][0]},mock,{MODEL},1\n")
    diff = subprocess.run(command, text=True, capture_output=True, cwd=directory, env=env)
    assert diff.returncode == 1 and "difference" in diff.stdout

    # SIGTERM with a call still in flight: after the drain it is cancelled, answered with 503
    # and settled, so no reservation is left behind and the process exits cleanly.
    with gateway() as proc, ThreadPoolExecutor(1) as pool:
        paused = pool.submit(request, TENANTS, "pause", 503)
        assert in_flight.wait(10), "provider never received request"
        proc.terminate()
        assert proc.wait(15) == 0, "SIGTERM with a call in flight did not exit cleanly"
        paused.result(timeout=5)
    release.set()
    time.sleep(0.1)
    release.clear()
    in_flight.clear()
    assert json.loads(ledger("pending")) == []

    with gateway() as proc, ThreadPoolExecutor(1) as pool:
        request(0, expected=429)
        # One writer per ledger: a second gateway is refused, read-only inspection still works.
        second = subprocess.run([binary, "serve", "--config", "gateway.toml"], cwd=directory,
                                env=env, capture_output=True, text=True, timeout=15)
        assert second.returncode != 0 and "in use by another process" in second.stderr, second
        assert ledger("verify").startswith("ledger chain verified")
        paused = pool.submit(request, TENANTS, "pause")
        try:
            assert in_flight.wait(10), "provider never received request"
            proc.kill()
            proc.wait(5)
        finally:
            release.set()
        assert isinstance(paused.exception(timeout=5), ConnectionError)
    holds = json.loads(ledger("pending"))
    assert len(holds) == 1 and holds[0]["key_id"] == f"tenant-{TENANTS}"
    with gateway():
        request(TENANTS, expected=429)
    assert json.loads(ledger("pending")) == holds
    print(ledger("verify").strip())
    print("Verified spend, SIGTERM drain and cancellation, backup restore, ledger lock, "
          "crash recovery and restart admission")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run with Python assertions enabled")
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer((HOST, 0), Provider) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            exercise(Path(sys.argv[1]).resolve(), Path(tmp), server.server_port)
        finally:
            server.shutdown()
