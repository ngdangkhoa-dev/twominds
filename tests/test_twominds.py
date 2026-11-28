"""Tests for TwoMinds. Everything runs offline against stub providers.

The stub replaces twominds.providers.http_post_json — the single network
function — so no test ever touches the real network or needs a real API key.
"""

from __future__ import annotations

import io
import json
import os
import threading
import urllib.request

import pytest

import twominds.providers as providers_mod
from twominds import core
from twominds.agreement import build_agreement_map, extract_numbers
from twominds.providers import Provider, build_providers


# ---------------------------------------------------------------------------
# Stub plumbing
# ---------------------------------------------------------------------------

class Stub:
    """Scripted answers keyed by model name. ``responder`` may be a callable
    receiving the prompt text (used for multi-round debate scripts)."""

    def __init__(self):
        self.by_model: dict[str, object] = {}
        self.calls: list[dict] = []  # captured requests: {url, headers, payload}

    def http(self, url, headers, payload, timeout=120.0):
        self.calls.append({"url": url, "headers": headers, "payload": payload})
        if "generativelanguage" in url:  # Gemini
            model = url.split("/models/")[1].split(":")[0]
            text = self._answer(model, payload["contents"][0]["parts"][0]["text"])
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}
        model = payload["model"]
        prompt = payload["messages"][-1]["content"]
        text = self._answer(model, prompt)
        return {"choices": [{"message": {"content": text}}]}

    def _answer(self, model, prompt):
        script = self.by_model[model]
        return script(prompt) if callable(script) else script


@pytest.fixture()
def stub(monkeypatch):
    s = Stub()
    monkeypatch.setattr(providers_mod, "http_post_json", s.http)
    return s


def make_providers(stub: Stub, gemini_text, groq_text) -> list[Provider]:
    stub.by_model["gemini-flash-lite-latest"] = gemini_text
    stub.by_model["openai/gpt-oss-120b"] = groq_text
    return [
        Provider(name="gemini", kind="gemini",
                 model="gemini-flash-lite-latest", api_key="test-key-g"),
        Provider(name="groq", kind="openai",
                 model="openai/gpt-oss-120b", api_key="test-key-q",
                 base_url=providers_mod.GROQ_BASE),
    ]


# ---------------------------------------------------------------------------
# Agreement map: agreement and conflict
# ---------------------------------------------------------------------------

def test_ask_agreement(stub):
    provs = make_providers(
        stub,
        "Use a timeout of 30 s for the request.\n\nConclusion: 30 s is enough.",
        "Set the timeout of 30 s and retry once.\n\nConclusion: 30 s works.",
    )
    result = core.ask(provs, "What timeout should I use?")
    assert len(result.answers) == 2
    assert any("timeout" in a and "30" in a for a in result.amap.agreed)
    assert result.amap.conflicts == []


def test_ask_conflict_on_numbers(stub):
    provs = make_providers(
        stub,
        "The API latency is 250 ms on the free tier.\n\nConclusion: fine.",
        "The API latency is 900 ms on the free tier.\n\nConclusion: fine.",
    )
    result = core.ask(provs, "What is the latency?")
    assert result.amap.has_conflicts
    assert any("latency" in c for c in result.amap.conflicts)


def test_extract_numbers_units():
    facts = extract_numbers("x", "Latency is 250 ms, budget is 1,250 USD, ratio 2.5 x.")
    got = {(f.context_key, f.unit): f.value for f in facts}
    assert got[("latency", "ms")] == 250
    assert got[("budget", "usd")] == 1250
    assert got[("ratio", "x")] == 2.5


# ---------------------------------------------------------------------------
# Missing keys -> provider skipped with a warning, no crash
# ---------------------------------------------------------------------------

def test_missing_keys_skip_providers(monkeypatch):
    for var in ("GEMINI_API_KEY", "GROQ_API_KEY", "TWOMINDS_COMPAT_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    provs, warnings = build_providers({})
    assert provs == []
    assert any("GEMINI_API_KEY" in w for w in warnings)
    assert any("GROQ_API_KEY" in w for w in warnings)


def test_one_key_one_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    provs, warnings = build_providers({})
    assert [p.name for p in provs] == ["gemini"]
    assert any("groq" in w for w in warnings)


def test_openai_compat_from_config(monkeypatch):
    monkeypatch.setenv("TWOMINDS_COMPAT_API_KEY", "k")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = {"providers": {
        "gemini": {"enabled": False},
        "groq": {"enabled": False},
        "openai-compat": {"enabled": True,
                          "base_url": "https://openrouter.ai/api/v1",
                          "model": "openai/gpt-4o-mini"},
    }}
    provs, warnings = build_providers(config)
    assert [p.name for p in provs] == ["openai-compat"]
    assert provs[0].base_url == "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------------------
# Judge: prompt must contain both answers; verdict returned
# ---------------------------------------------------------------------------

def test_judge_receives_both_answers(stub):
    def judge_script(prompt):
        if "You are the JUDGE" in prompt:
            assert "ALPHA-UNIQUE-250" in prompt
            assert "BETA-UNIQUE-900" in prompt
            return "COMMON GROUND...\nVERDICT — measure it.\nCONFIDENCE — low."
        return "The latency is 900 ms. BETA-UNIQUE-900"

    provs = make_providers(
        stub,
        "The latency is 250 ms. ALPHA-UNIQUE-250",
        judge_script,
    )
    judge = provs[1]
    result = core.ask(provs, "Latency?", judge=judge)
    assert result.verdict is not None and "CONFIDENCE" in result.verdict
    judge_calls = [c for c in stub.calls
                   if "You are the JUDGE" in json.dumps(c["payload"])]
    assert judge_calls, "judge endpoint was never called"


# ---------------------------------------------------------------------------
# HTTP layer: browser User-Agent is really sent (Groq 403 lesson)
# ---------------------------------------------------------------------------

def test_browser_user_agent_header(monkeypatch):
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "hi"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        captured["ua"] = req.get_header("User-agent")
        captured["auth"] = req.get_header("Authorization")
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    p = Provider(name="groq", kind="openai", model="openai/gpt-oss-120b",
                 api_key="k", base_url=providers_mod.GROQ_BASE)
    assert p.chat("hello") == "hi"
    assert captured["ua"] and "Mozilla" in captured["ua"]
    assert captured["auth"] == "Bearer k"


# ---------------------------------------------------------------------------
# Review mode: file reading + truncation
# ---------------------------------------------------------------------------

def test_review_truncates_long_file(tmp_path):
    big = tmp_path / "big.py"
    big.write_text("x = 1\n" * 5000, encoding="utf-8")  # 30k chars
    text, truncated = core.gather_review_text(big, limit=1000)
    assert truncated is True
    assert len(text) == 1000


def test_review_end_to_end(stub, tmp_path):
    code_file = tmp_path / "app.py"
    code_file.write_text("def add(a, b):\n    return a - b  # suspicious\n",
                         encoding="utf-8")
    provs = make_providers(
        stub,
        "The subtraction in add is a bug.\n\nVerdict: fix it.",
        "The subtraction in add is a bug.\n\nVerdict: fix it.",
    )
    result = core.review(provs, code_file)
    assert len(result.answers) == 2
    sent = json.dumps([c["payload"] for c in stub.calls])
    assert "suspicious" in sent  # file contents really reached the providers


# ---------------------------------------------------------------------------
# Debate: two rounds, mind-change detection
# ---------------------------------------------------------------------------

def test_debate_two_rounds_and_change(stub):
    def gemini_script(prompt):
        return "The budget is 500 USD.\n\nConclusion: 500 USD is the budget."

    def groq_script(prompt):
        if "Another AI answered" in prompt:
            return "The budget is 450 USD.\n\nConclusion: I revised it to 450 USD."
        return "The budget is 500 USD.\n\nConclusion: 500 USD is the budget."

    provs = make_providers(stub, gemini_script, groq_script)
    result = core.debate(provs, "What budget?")
    assert len(result.round1) == 2 and len(result.round2) == 2
    assert any("450" in c for c in result.changes), result.changes
    assert any("no position change" in c for c in result.changes), result.changes


# ---------------------------------------------------------------------------
# Config + history
# ---------------------------------------------------------------------------

def test_load_config_toml(tmp_path):
    cfg = tmp_path / "twominds.toml"
    cfg.write_text('[providers.groq]\nmodel = "llama-3.3-70b-versatile"\n',
                   encoding="utf-8")
    loaded = core.load_config(cfg)
    assert loaded["providers"]["groq"]["model"] == "llama-3.3-70b-versatile"


def test_history_contains_no_keys(stub, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provs = make_providers(stub, "Answer one.", "Answer two.")
    for p in provs:
        p.api_key = "SECRET-KEY-DO-NOT-LEAK"
    result = core.ask(provs, "A question?")
    path = core.save_history(core.render_report(result, "ask"))
    content = path.read_text(encoding="utf-8")
    assert "SECRET-KEY-DO-NOT-LEAK" not in content
    assert "A question?" in content


# ---------------------------------------------------------------------------
# Web UI: home page serves 200
# ---------------------------------------------------------------------------

def test_serve_homepage(stub):
    from twominds.webui import serve

    provs = make_providers(stub, "A.", "B.")
    server = serve(provs, [], host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as resp:
            body = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Two" in body and "Minds" in body
            assert "Convene the council" in body
    finally:
        server.shutdown()
        server.server_close()


def test_agreement_map_ignores_single_mentions():
    amap = build_agreement_map({"only": "The latency is 250 ms."})
    assert amap.agreed == [] and amap.conflicts == []
