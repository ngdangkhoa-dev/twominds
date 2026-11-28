"""Command-line interface for TwoMinds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .agreement import render_map
from .core import (
    ask, debate, load_config, render_debate_report, render_report, review,
    save_history,
)
from .providers import Provider, build_providers

EXAMPLE_CONFIG = """\
# twominds.toml — copy this shape, keep keys in environment variables only.
[providers.gemini]
enabled = true
model = "gemini-flash-lite-latest"

[providers.groq]
enabled = true
model = "openai/gpt-oss-120b"

# [providers.openai-compat]
# enabled = true
# base_url = "https://openrouter.ai/api/v1"
# model = "openai/gpt-4o-mini"
"""


def _providers_or_exit(args) -> tuple[list[Provider], list[str]]:
    config = load_config(getattr(args, "config", None))
    providers, warnings = build_providers(config)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    # CLI --model overrides the model of the FIRST matching --provider target,
    # or of every provider when no specific target is named.
    if getattr(args, "model", None):
        for p in providers:
            p.model = args.model
    if len(providers) < 2 and getattr(args, "cmd", "") in ("ask", "review", "debate"):
        print(
            "error: TwoMinds needs at least 2 configured providers with API keys "
            "in the environment (GEMINI_API_KEY, GROQ_API_KEY, ...). "
            "A council of one is just an opinion.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return providers, warnings


def _pick_judge(providers: list[Provider], judge_name: str | None) -> Provider | None:
    if not judge_name:
        return None
    for p in providers:
        if p.name == judge_name or p.display() == judge_name:
            return p
    print(f"error: judge provider '{judge_name}' is not configured", file=sys.stderr)
    raise SystemExit(2)


def _print_result(result) -> None:
    for label, text in result.answers.items():
        print(f"\n===== {label} =====\n{text}")
    for label, err in result.errors.items():
        print(f"\n===== {label} =====\nERROR: {err}", file=sys.stderr)
    if result.amap is not None:
        print("\n" + render_map(result.amap))
    if result.verdict:
        print(f"\n===== JUDGE ({result.judge_label}) =====\n{result.verdict}")


def _finish(args, markdown: str) -> None:
    saved = save_history(markdown)
    print(f"\n(history saved to {saved})", file=sys.stderr)
    if getattr(args, "report", None):
        Path(args.report).write_text(markdown, encoding="utf-8")
        print(f"(report written to {args.report})", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="twominds",
        description="TwoMinds — an AI council that cross-checks itself.",
    )
    parser.add_argument("--version", action="version", version=f"twominds {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", default=None, help="path to twominds.toml")
        sp.add_argument("--model", default=None, help="override the model for all providers")
        sp.add_argument("--judge", default=None,
                        help="provider name to act as judge (e.g. gemini, groq)")
        sp.add_argument("--report", default=None, help="also write a Markdown report here")

    p_ask = sub.add_parser("ask", help="ask the council a question")
    p_ask.add_argument("question")
    common(p_ask)

    p_review = sub.add_parser("review", help="council code review of a file or directory")
    p_review.add_argument("path")
    p_review.add_argument("--diff", action="store_true",
                          help="review the git diff of the path instead of its contents")
    common(p_review)

    p_debate = sub.add_parser("debate", help="two-round debate between two AIs")
    p_debate.add_argument("topic")
    common(p_debate)

    p_serve = sub.add_parser("serve", help="run the local web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--config", default=None)

    sub.add_parser("init-config", help="print an example twominds.toml")

    args = parser.parse_args(argv)

    if args.cmd == "init-config":
        print(EXAMPLE_CONFIG)
        return 0

    if args.cmd == "serve":
        from .webui import serve
        config = load_config(args.config)
        providers, warnings = build_providers(config)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if len(providers) < 2:
            print("error: serve needs at least 2 providers with API keys set",
                  file=sys.stderr)
            return 2
        server = serve(providers, warnings, host=args.host, port=args.port)
        print(f"TwoMinds web UI at http://{args.host}:{args.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0

    providers, _warnings = _providers_or_exit(args)
    judge = _pick_judge(providers, getattr(args, "judge", None))

    if args.cmd == "ask":
        result = ask(providers, args.question, judge=judge)
        _print_result(result)
        _finish(args, render_report(result, "ask"))
    elif args.cmd == "review":
        result = review(providers, args.path, diff=args.diff, judge=judge)
        _print_result(result)
        _finish(args, render_report(result, "review"))
    elif args.cmd == "debate":
        result = debate(providers, args.topic)
        for label, text in result.round1.items():
            print(f"\n===== ROUND 1 — {label} =====\n{text}")
        for label, text in result.round2.items():
            print(f"\n===== ROUND 2 — {label} =====\n{text}")
        print("\nWHO CHANGED THEIR MIND (heuristic):")
        for change in result.changes:
            print(f"  - {change}")
        _finish(args, render_debate_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
