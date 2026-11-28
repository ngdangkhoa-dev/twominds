#!/usr/bin/env python3
"""TwoMinds demo with two FAKE AIs — no network, no API keys needed.

It monkeypatches the single HTTP function in twominds.providers, so the real
council code (parallel calls, agreement map, judge) runs end to end against
scripted answers:

  Scenario 1 — the AIs DISAGREE on a number  -> the map must flag a conflict.
  Scenario 2 — the AIs AGREE on a number     -> the map must report agreement.
  Scenario 3 — a JUDGE synthesises a verdict from both answers.

Run:  python examples/demo_stub.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

os.environ.setdefault("GEMINI_API_KEY", "demo-fake-key")
os.environ.setdefault("GROQ_API_KEY", "demo-fake-key")

import twominds.providers as providers
from twominds.core import ask, load_config
from twominds.providers import build_providers
from twominds.agreement import render_map

# The script the fake AIs follow. Swapped between scenarios.
SCRIPT: dict[str, str] = {}


def fake_http_post_json(url, headers, payload, timeout=120.0):
    """Stand-in for providers.http_post_json — never touches the network."""
    if "generativelanguage" in url:  # Gemini wire format
        text = SCRIPT["gemini"]
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    # OpenAI-compatible wire format (Groq here). The judge prompt is recognised
    # by its wording.
    prompt = payload["messages"][-1]["content"]
    if "You are the JUDGE" in prompt:
        text = (
            "1. COMMON GROUND — both answers discuss the same API latency.\n"
            "2. DISAGREEMENTS — the latency figure itself.\n"
            "3. VERDICT — treat the latency as unproven until measured locally.\n"
            "4. CONFIDENCE — medium, because the council disagrees on the key figure."
        )
    else:
        text = SCRIPT["groq"]
    return {"choices": [{"message": {"content": text}}]}


providers.http_post_json = fake_http_post_json


def show(title: str, result) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)
    for label, text in result.answers.items():
        print(f"\n--- {label} ---\n{text}")
    print()
    print(render_map(result.amap))
    if result.verdict:
        print(f"\n--- JUDGE ({result.judge_label}) ---\n{result.verdict}")
    print()


def main() -> None:
    provs, warnings = build_providers(load_config("/nonexistent/twominds.toml"))
    assert len(provs) == 2, f"expected 2 stub providers, got {len(provs)}: {warnings}"

    # Scenario 1: conflicting latency figures.
    SCRIPT["gemini"] = (
        "The API latency is 250 ms on the free tier.\n\n"
        "Conclusion: latency is fine for a small app."
    )
    SCRIPT["groq"] = (
        "The API latency is 900 ms on the free tier.\n\n"
        "Conclusion: latency is fine for a small app."
    )
    r1 = ask(provs, "What is the free-tier API latency?")
    show("SCENARIO 1 — AIs disagree on the number", r1)
    assert r1.amap.has_conflicts, "scenario 1 must produce a conflict"
    assert any("latency" in c for c in r1.amap.conflicts), r1.amap.conflicts
    print(">> OK: conflict on 'latency' detected.\n")

    # Scenario 2: agreeing timeout figures.
    SCRIPT["gemini"] = "Use a timeout of 30 s for the request.\n\nConclusion: 30 s is enough."
    SCRIPT["groq"] = "Set the timeout of 30 s and retry once.\n\nConclusion: 30 s works."
    r2 = ask(provs, "What timeout should I use?")
    show("SCENARIO 2 — AIs agree on the number", r2)
    assert any("timeout" in a for a in r2.amap.agreed), r2.amap.agreed
    print(">> OK: agreement on 'timeout' detected.\n")

    # Scenario 3: judge over scenario 1's disagreement.
    SCRIPT["gemini"] = (
        "The API latency is 250 ms on the free tier.\n\n"
        "Conclusion: latency is fine for a small app."
    )
    SCRIPT["groq"] = (
        "The API latency is 900 ms on the free tier.\n\n"
        "Conclusion: latency is fine for a small app."
    )
    judge = next(p for p in provs if p.name == "groq")
    r3 = ask(provs, "What is the free-tier API latency?", judge=judge)
    show("SCENARIO 3 — judge verdict over a disagreement", r3)
    assert r3.verdict and "CONFIDENCE" in r3.verdict
    print(">> OK: judge produced a verdict with a confidence level.\n")

    print("Demo finished: conflict detection, agreement detection and judging all work offline.")


if __name__ == "__main__":
    main()
