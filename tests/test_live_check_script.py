"""The live check script's own logic: no network, no API keys, no app started."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live_check.py"
spec = importlib.util.spec_from_file_location("live_check", SCRIPT)
live_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_check)


class StubApp:
    """Answers like the app would, from canned values."""

    def __init__(self, summary: dict, health: dict):
        self._summary, self._health, self.prompts = summary, health, []

    def chat(self, prompt: str) -> dict:
        self.prompts.append(prompt)
        repeat = self.prompts.count(prompt) > 1
        return {"cached": repeat, "response": "warm",
                "cache_error": None if repeat else "embedding failed: AuthenticationError"}

    def summary(self) -> dict:
        return self._summary

    def health(self) -> dict:
        return self._health


OUTAGE_HEALTH = {"cache_entries": 2, "indexed_entries": 0}


def test_missing_key_stops_before_anything_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    started = []
    monkeypatch.setattr(live_check.App, "start", lambda *a, **k: started.append(a) or True)

    assert live_check.main(["--fakeredis", "--env-file", str(tmp_path / "missing.env")]) == 2
    assert "Missing ANTHROPIC_API_KEY" in capsys.readouterr().out and started == []


def test_keys_can_come_from_the_env_file(monkeypatch, tmp_path):
    for key in live_check.KEYS:
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text('# keys\nANTHROPIC_API_KEY="sk-ant-test"\nOPENAI_API_KEY=sk-test  # comment\nEMPTY=\n')

    assert live_check.read_env_file(env)["OPENAI_API_KEY"] == "sk-test"
    assert live_check.read_env_file(env)["ANTHROPIC_API_KEY"] == "sk-ant-test"
    assert live_check.missing_keys(env) == []
    assert live_check.missing_keys(tmp_path / "none.env") == list(live_check.KEYS)


def test_outage_checks_pass_on_an_honest_hit_rate():
    summary = {"hits": 1, "misses": 2, "hit_rate": 1 / 3, "exact_only_entries": 2}
    check = live_check.Check()
    live_check.run_outage(StubApp(summary, OUTAGE_HEALTH), check, "t")
    assert check.ok and len(check.results) == 4


@pytest.mark.parametrize("summary", [
    {"hits": 1, "misses": 0, "hit_rate": 1.0, "exact_only_entries": 2},  # outage misses left out (before PR #11)
    {"hits": 1, "misses": 2, "hit_rate": 1 / 3, "exact_only_entries": 0},  # exact-only answers not counted
])
def test_outage_checks_fail_on_wrong_numbers(summary):
    check = live_check.Check()
    live_check.run_outage(StubApp(summary, OUTAGE_HEALTH), check, "t")
    assert not check.ok


def test_restart_check_needs_the_stored_answers():
    check = live_check.Check()
    live_check.run_restart(StubApp({"exact_only_entries": 0}, {"cache_entries": 0, "indexed_entries": 0}), check)
    assert not check.ok


def test_read_sse_reads_what_the_app_sends():
    from app.main import sse

    body = sse("start", {"cached": False}) + sse("delta", "line one\nline two") + sse("done", {"response": "x"})
    lines = [line + b"\n" for line in body.encode().split(b"\n")]
    assert list(live_check.read_sse(lines)) == [
        ("start", {"cached": False}), ("delta", {"text": "line one\nline two"}), ("done", {"response": "x"})]


class StreamApp:
    """Streams like the app would: a miss in pieces, then the same prompt from the cache in one piece."""

    def __init__(self, pieces=("A lighthouse ", "sweeps the dark."), stored=True):
        self.pieces, self.stored, self.prompts = pieces, stored, []
        self.entries = {"cache_entries": 2, "indexed_entries": 0}

    def chat_stream(self, prompt):
        text = "".join(self.pieces)
        self.prompts.append(prompt)
        if self.prompts.count(prompt) > 1:
            done = {"response": text, "cached": True}
            return [("start", {"cached": True}, 0.0), ("delta", {"text": text}, 0.0), ("done", done, 0.0)]
        if self.stored:
            self.entries = {"cache_entries": 3, "indexed_entries": 1}
        done = {"response": text, "cached": False, "stop_reason": "end_turn",
                "entry_id": 7 if self.stored else None, "cache_error": None}
        return ([("start", {"cached": False}, 0.5)] + [("delta", {"text": p}, 0.6) for p in self.pieces]
                + [("done", done, 1.0)])

    def health(self):
        return dict(self.entries)


def test_stream_checks_pass_on_a_streamed_and_stored_answer():
    check = live_check.Check()
    live_check.run_stream(StreamApp(), check, "t")
    assert check.ok and len(check.results) == 4


@pytest.mark.parametrize("stream_app", [
    StreamApp(pieces=("All at once.",)),  # not streamed: the whole answer in one piece
    StreamApp(stored=False),  # streamed but never stored
])
def test_stream_checks_fail_when_not_streamed_or_not_stored(stream_app):
    check = live_check.Check()
    live_check.run_stream(stream_app, check, "t")
    assert not check.ok
