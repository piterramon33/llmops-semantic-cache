"""Live check: run the cache against the real OpenAI and Anthropic APIs and check what it reports.

Three runs, each starting the app on its own:

  A. Answers expire (TTL 20 s, sweep every 5 s): a stored answer is counted and indexed, then
     leaves both the count and the index.
  B. Embedding outage (OpenAI key replaced with an invalid one): a miss is still answered, an exact
     repeat comes from the cache, the hit rate counts the misses, and the answers are kept for exact
     repeats only.
  C. Restart on B's data: the exact-only answers are still counted. Then, with embeddings back, a
     streamed answer (stream: true) arrives in several pieces, the final event carries the same
     text, the answer is stored and indexed, and a repeat streams from the cache in one piece.

It needs ANTHROPIC_API_KEY and OPENAI_API_KEY, from the environment or .env. It makes four short
Claude calls at low effort and a few embedding calls: well under one cent in total.

It writes under a key prefix of its own and deletes those keys when it ends, so it leaves an
existing cache alone. With --fakeredis it needs no Redis server at all, but then Redis's own
expiry and eviction are fakeredis's, not the real thing.

    pip install -r requirements-dev.txt
    python scripts/live_check.py --fakeredis
    python scripts/live_check.py --redis-url redis://localhost:6379/0
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")
INVALID_OPENAI_KEY = "sk-invalid-on-purpose-for-the-live-check"


class Check:
    def __init__(self) -> None:
        self.results: list[tuple[str, bool]] = []

    def __call__(self, name: str, ok: bool) -> bool:
        self.results.append((name, ok))
        print(("  PASS " if ok else "  FAIL ") + name, flush=True)
        return ok

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(ok for _, ok in self.results)


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of a .env file (comments, blank lines and surrounding quotes ignored)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #", 1)[0].strip().strip("'\"")
        values[key.strip()] = value
    return values


def missing_keys(env_file: Path) -> list[str]:
    from_file = read_env_file(env_file)
    return [k for k in KEYS if not (os.environ.get(k) or from_file.get(k))]


def read_sse(lines: Iterable[bytes]) -> Iterator[tuple[str, object]]:
    """(event, data) for each server-sent event in a response body read line by line."""
    event, data = "message", []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield event, json.loads("\n".join(data))


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


class App:
    """The app in a child process, with settings passed as environment variables."""

    def __init__(self, port: int, env_file: Path, log_dir: Path) -> None:
        self.port, self.env_file, self.log_dir = port, env_file, log_dir
        self.base = f"http://127.0.0.1:{port}"
        self.api_key = secrets.token_urlsafe(24)  # the app runs with this key, so the auth check is exercised too
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None

    def start(self, label: str, settings: dict[str, str], timeout: float) -> bool:
        env = {**read_env_file(self.env_file), **os.environ, **settings, "CACHE_API_KEY": self.api_key}
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        self.log_path = self.log_dir / f"app_{label}.log"
        log = self.log_path.open("w", encoding="utf-8")
        cmd = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
               "--port", str(self.port), "--workers", "1"]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            if self.proc.poll() is not None:
                print(f"  app ({label}) exited during startup:\n{self.log_tail()}")
                return False
            try:
                self.get("/healthz", timeout=3)
                print(f"  app ({label}) up after {time.monotonic() - started:.0f} s", flush=True)
                return True
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        print(f"  app ({label}) not up after {timeout:.0f} s:\n{self.log_tail()}")
        return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)
        self.proc = None

    def log_tail(self, lines: int = 15) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])

    def get(self, path: str, timeout: float = 30) -> dict:
        req = urllib.request.Request(self.base + path, headers={"authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, prompt: str) -> dict:
        req = urllib.request.Request(self.base + "/v1/chat", data=json.dumps({"prompt": prompt}).encode(),
                                     headers={"content-type": "application/json",
                                              "authorization": f"Bearer {self.api_key}"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.load(r)
        shown = {k: body.get(k) for k in ("cached", "cache_error", "verification", "cost_usd", "latency_ms")}
        print(f"    {prompt[:48]!r} -> {shown}", flush=True)
        return body

    def chat_stream(self, prompt: str) -> list[tuple[str, object, float]]:
        """POST /v1/chat with stream: true: each event, with the seconds since the request was sent."""
        req = urllib.request.Request(self.base + "/v1/chat",
                                     data=json.dumps({"prompt": prompt, "stream": True}).encode(),
                                     headers={"content-type": "application/json",
                                              "authorization": f"Bearer {self.api_key}"}, method="POST")
        started = time.monotonic()
        with urllib.request.urlopen(req, timeout=180) as r:
            events = [(event, data, time.monotonic() - started) for event, data in read_sse(r)]
        names = [event for event, _, _ in events]
        pieces = names.count("delta")
        first = next((t for event, _, t in events if event == "delta"), None)
        when = f"first text after {first:.2f} s, " if first is not None else ""
        last = f"{names[-1]} after {events[-1][2]:.2f} s" if events else "none"
        print(f"    {prompt[:48]!r} streamed {pieces} piece{'' if pieces == 1 else 's'}: {when}last event {last}", flush=True)
        return events

    def health(self) -> dict:
        h = self.get("/healthz")
        return {k: h.get(k) for k in ("cache_entries", "indexed_entries")}

    def summary(self) -> dict:
        s = self.get("/api/metrics?events=0")["summary"]
        return {k: s.get(k) for k in ("requests", "hits", "misses", "degraded", "hit_rate", "exact_only_entries")}


def run_expiry(app: App, check: Check, tag: str) -> None:
    app.chat(f"Reply with one word: the colour of a clear daytime sky. (live check {tag})")
    h = app.health()
    check(f"stored answer counted and indexed {h}", h == {"cache_entries": 1, "indexed_entries": 1})
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        time.sleep(3)
        h = app.health()
        if h == {"cache_entries": 0, "indexed_entries": 0}:
            break
    check(f"expired answer left the count and the index within 60 s {h}",
          h == {"cache_entries": 0, "indexed_entries": 0})


def run_outage(app: App, check: Check, tag: str) -> None:
    first_prompt = f"Reply with one word: the opposite of cold. (live check {tag})"
    first = app.chat(first_prompt)
    check("miss answered by the model despite the outage",
          not first["cached"] and (first.get("cache_error") or "").startswith("embedding failed"))
    repeat = app.chat(first_prompt)
    check("exact repeat served from the cache", repeat["cached"] and repeat["response"] == first["response"])
    app.chat(f"Reply with one word: the opposite of up. (live check {tag})")
    s = app.summary()
    check(f"hit rate counts the outage misses: 1 hit in 3 lookups {s}",
          (s["hits"], s["misses"]) == (1, 2) and abs(s["hit_rate"] - 1 / 3) < 1e-9)
    h = app.health()
    check(f"2 answers stored for exact repeats only, none indexed {h}",
          h == {"cache_entries": 2, "indexed_entries": 0} and s["exact_only_entries"] == 2)


def run_restart(app: App, check: Check) -> None:
    s, h = app.summary(), app.health()
    check(f"after a restart the exact-only answers are still counted {h}",
          h["cache_entries"] == 2 and s["exact_only_entries"] == 2)


def run_stream(app: App, check: Check, tag: str) -> None:
    prompt = f"In four short sentences, describe a lighthouse at night. (live check {tag})"
    before = app.health()
    events = app.chat_stream(prompt)
    names = [event for event, _, _ in events]
    errors = [data for event, data, _ in events if event == "error"]
    deltas = [data["text"] for event, data, _ in events if event == "delta"]
    done = next((data for event, data, _ in events if event == "done"), None)
    check(f"miss streamed as start, several pieces of text, done (errors: {errors})",
          names[:1] == ["start"] and events[0][1] == {"cached": False} and len(deltas) >= 2
          and names[-1:] == ["done"] and not errors)
    check("final event carries the streamed text, finished and stored",
          done is not None and done["response"] == "".join(deltas) and not done["cached"]
          and done["stop_reason"] == "end_turn" and done["entry_id"] is not None and done["cache_error"] is None)
    h = app.health()
    check(f"streamed answer counted and indexed {before} -> {h}",
          h == {"cache_entries": before["cache_entries"] + 1, "indexed_entries": before["indexed_entries"] + 1})
    repeat = app.chat_stream(prompt)
    check("repeat streamed from the cache in one piece",
          done is not None and [event for event, _, _ in repeat] == ["start", "delta", "done"]
          and repeat[0][1] == {"cached": True} and repeat[1][1]["text"] == done["response"]
          and repeat[2][1]["cached"])


def start_fakeredis() -> tuple[str, object]:
    from fakeredis import TcpFakeServer

    server = TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return f"redis://{host}:{port}/0", server


def delete_keys(redis_url: str, prefix: str) -> int:
    import redis

    client = redis.Redis.from_url(redis_url)
    try:
        keys = list(client.scan_iter(match=f"{prefix}*", count=500))
        if keys:
            client.delete(*keys)
        return len(keys)
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--fakeredis", action="store_true", help="serve fakeredis instead of using a Redis server")
    where.add_argument("--redis-url", help="Redis to use (default: REDIS_URL, else redis://localhost:6379/0)")
    parser.add_argument("--port", type=int, default=8020, help="port for the app (default 8020)")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="where to read API keys from")
    parser.add_argument("--startup-timeout", type=float, default=600, help="seconds to wait for each app start")
    args = parser.parse_args(argv)

    missing = missing_keys(args.env_file)
    if missing:
        print(f"Missing {', '.join(missing)}: set it in the environment or in {args.env_file}. Nothing was run.")
        return 2
    if port_in_use(args.port):
        print(f"Port {args.port} is in use: pass another one with --port. Nothing was run.")
        return 2

    fake = None
    if args.fakeredis:
        redis_url, fake = start_fakeredis()
        print(f"fakeredis serving on {redis_url}")
    else:
        redis_url = args.redis_url or os.environ.get("REDIS_URL") or "redis://localhost:6379/0"

    tag = uuid.uuid4().hex[:8]
    prefix = f"livecheck-{tag}"
    check = Check()
    app = App(args.port, args.env_file, Path(tempfile.mkdtemp(prefix="live-check-")))
    common = {"REDIS_URL": redis_url, "EMBEDDER": "openai", "CLAUDE_EFFORT": "low", "CLAUDE_MAX_TOKENS": "2000"}
    print(f"Redis {redis_url}, key prefix {prefix}, app logs in {app.log_dir}")
    try:
        print("A. answers expire (TTL 20 s, sweep every 5 s)")
        if check("app started", app.start("A", {**common, "REDIS_PREFIX": f"{prefix}-a", "CACHE_TTL_SECONDS": "20",
                                                "PRUNE_INTERVAL_SECONDS": "5"}, args.startup_timeout)):
            run_expiry(app, check, tag)
        app.stop()

        print("B. embedding outage (invalid OpenAI key)")
        outage = {**common, "REDIS_PREFIX": f"{prefix}-b", "OPENAI_API_KEY": INVALID_OPENAI_KEY}
        if check("app started", app.start("B", outage, args.startup_timeout)):
            run_outage(app, check, tag)
        app.stop()

        print("C. restart on B's data, then a streamed answer")
        restart = {**common, "REDIS_PREFIX": f"{prefix}-b"}
        if check("app started", app.start("C", restart, args.startup_timeout)):
            run_restart(app, check)
            run_stream(app, check, tag)
    except Exception as exc:  # noqa: BLE001 - report and still clean up
        check(f"unexpected error: {type(exc).__name__}: {exc}", False)
        print(app.log_tail())
    finally:
        app.stop()
        try:
            print(f"cleanup: deleted {delete_keys(redis_url, prefix)} keys under {prefix}")
        except Exception as exc:  # noqa: BLE001
            print(f"cleanup: could not delete keys under {prefix}: {exc}")
        if fake is not None:
            fake.shutdown()
            fake.server_close()

    passed = sum(ok for _, ok in check.results)
    print(f"{'OK' if check.ok else 'FAILED'}: {passed} of {len(check.results)} checks passed")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
