"""Core orchestration for TwoMinds: ask, review, debate, judge, reports."""

from __future__ import annotations

import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .agreement import AgreementMap, build_agreement_map, render_map
from .providers import Provider, ProviderError

DEFAULT_FILE_LIMIT = 60_000  # characters of code/text fed to the models

SYSTEM_COUNCIL = (
    "You are one member of an AI council. Answer directly and concretely. "
    "State figures with their units. End with a one-line conclusion."
)
SYSTEM_REVIEW = (
    "You are one member of an AI code-review council. Review for bugs, risks "
    "and uncertain spots only. Be concrete: cite the file/line pattern you mean. "
    "End with a one-line verdict."
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict:
    """Load twominds.toml from the current directory (or an explicit path)."""
    cfg_path = Path(path) if path else Path.cwd() / "twominds.toml"
    if cfg_path.is_file():
        with open(cfg_path, "rb") as fh:
            return tomllib.load(fh)
    return {}


# ---------------------------------------------------------------------------
# Running providers in parallel
# ---------------------------------------------------------------------------

@dataclass
class CouncilResult:
    question: str
    answers: dict[str, str] = field(default_factory=dict)   # label -> text
    errors: dict[str, str] = field(default_factory=dict)    # label -> error
    amap: AgreementMap | None = None
    verdict: str | None = None
    judge_label: str | None = None


def run_parallel(providers: list[Provider], prompt: str,
                 system: str | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """Ask every provider the same prompt, in parallel. Failures are collected,
    not raised — a dead provider must not sink the council."""
    answers: dict[str, str] = {}
    errors: dict[str, str] = {}

    def _one(p: Provider) -> tuple[str, str | None, str | None]:
        try:
            return p.display(), p.chat(prompt, system), None
        except Exception as exc:  # ProviderError or anything unexpected
            return p.display(), None, str(exc)

    with ThreadPoolExecutor(max_workers=max(1, len(providers))) as pool:
        for label, text, err in pool.map(_one, providers):
            if text is not None:
                answers[label] = text
            else:
                errors[label] = err or "unknown error"
    return answers, errors


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are the JUDGE of an AI council. Below is a question and the
independent answers given by several AIs. Do not simply repeat them.

QUESTION:
{question}

ANSWERS:
{answers}

Write exactly these sections:
1. COMMON GROUND — what the answers agree on.
2. DISAGREEMENTS — where they differ, especially any numbers or recommendations.
3. VERDICT — your final answer to the question.
4. CONFIDENCE — one of: low / medium / high, followed by one sentence explaining why.
"""


def run_judge(judge: Provider, question: str, answers: dict[str, str]) -> str:
    joined = "\n\n".join(f"### {label}\n{text}" for label, text in answers.items())
    prompt = JUDGE_PROMPT.format(question=question, answers=joined)
    return judge.chat(prompt)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def ask(providers: list[Provider], question: str,
        judge: Provider | None = None) -> CouncilResult:
    answers, errors = run_parallel(providers, question, SYSTEM_COUNCIL)
    result = CouncilResult(question=question, answers=answers, errors=errors)
    if answers:
        result.amap = build_agreement_map(answers)
    if judge is not None and answers:
        result.verdict = run_judge(judge, question, answers)
        result.judge_label = judge.display()
    return result


def gather_review_text(path: str | Path, diff: bool = False,
                       limit: int = DEFAULT_FILE_LIMIT) -> tuple[str, bool]:
    """Return (text, truncated) for review mode."""
    target = Path(path)
    if diff:
        proc = subprocess.run(
            ["git", "-C", str(target if target.is_dir() else target.parent),
             "diff", "HEAD"],
            capture_output=True, text=True, timeout=60,
        )
        text = proc.stdout or "(empty diff)"
    elif target.is_file():
        text = target.read_text(encoding="utf-8", errors="replace")
    elif target.is_dir():
        chunks: list[str] = []
        for fp in sorted(target.rglob("*")):
            if fp.is_file() and ".git" not in fp.parts and "__pycache__" not in fp.parts:
                try:
                    chunks.append(f"\n===== {fp.relative_to(target)} =====\n"
                                  + fp.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    continue
        text = "".join(chunks)
    else:
        raise FileNotFoundError(f"no such file or directory: {path}")
    truncated = len(text) > limit
    return text[:limit], truncated


def review(providers: list[Provider], path: str | Path, diff: bool = False,
           judge: Provider | None = None,
           limit: int = DEFAULT_FILE_LIMIT) -> CouncilResult:
    text, truncated = gather_review_text(path, diff=diff, limit=limit)
    question = f"Review the following code for bugs, risks and uncertain spots."
    if truncated:
        question += f" (Note: input was truncated to {limit} characters.)"
    prompt = f"{question}\n\n{text}"
    answers, errors = run_parallel(providers, prompt, SYSTEM_REVIEW)
    result = CouncilResult(question=f"review of {path}", answers=answers, errors=errors)
    if answers:
        result.amap = build_agreement_map(answers)
    if judge is not None and answers:
        result.verdict = run_judge(judge, prompt, answers)
        result.judge_label = judge.display()
    return result


@dataclass
class DebateResult:
    topic: str
    round1: dict[str, str] = field(default_factory=dict)
    round2: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    changes: list[str] = field(default_factory=list)


def _changed_points(label: str, before: str, after: str) -> list[str]:
    """Heuristic: which conclusion/number positions moved between rounds."""
    notes: list[str] = []
    map_before = build_agreement_map({label: before})
    map_after = build_agreement_map({label: after})
    nums_before = {(f.context_key, f.unit): f.value
                   for f in _facts(label, before)}
    nums_after = {(f.context_key, f.unit): f.value
                  for f in _facts(label, after)}
    for key in sorted(set(nums_before) & set(nums_after)):
        if nums_before[key] != nums_after[key]:
            notes.append(
                f"{label}: changed '{key[0]}' from {nums_before[key]:g} to {nums_after[key]:g}"
            )
    concl_before = set(map_before.conclusions.get(label, []))
    concl_after = set(map_after.conclusions.get(label, []))
    if concl_before != concl_after:
        notes.append(f"{label}: conclusion lines changed between rounds")
    if not notes:
        notes.append(f"{label}: no position change detected (heuristic)")
    return notes


def _facts(label: str, text: str):
    from .agreement import extract_numbers
    return extract_numbers(label, text)


def debate(providers: list[Provider], topic: str) -> DebateResult:
    if len(providers) < 2:
        raise ValueError("debate needs at least 2 providers")
    result = DebateResult(topic=topic)
    # Round 1: independent answers.
    r1, errors = run_parallel(providers, topic, SYSTEM_COUNCIL)
    result.round1 = r1
    result.errors.update(errors)
    labels = list(r1)
    if len(labels) < 2:
        return result
    # Round 2: each sees the other's round-1 answer and must rebut/revise.
    by_label = {p.display(): p for p in providers if p.display() in r1}

    def _round2(label: str) -> tuple[str, str | None, str | None]:
        other = next(l for l in labels if l != label)
        prompt = (
            f"Topic: {topic}\n\nYour first answer was:\n{r1[label]}\n\n"
            f"Another AI answered:\n{r1[other]}\n\n"
            "Rebut what is wrong in the other answer, keep what is right in yours, "
            "and give your REVISED final answer. If you changed your mind on any "
            "figure or conclusion, say so explicitly."
        )
        try:
            return label, by_label[label].chat(prompt, SYSTEM_COUNCIL), None
        except Exception as exc:
            return label, None, str(exc)

    with ThreadPoolExecutor(max_workers=len(labels)) as pool:
        for label, text, err in pool.map(_round2, labels):
            if text is not None:
                result.round2[label] = text
            else:
                result.errors[label] = err or "unknown error"
    for label in labels:
        if label in result.round2:
            result.changes += _changed_points(label, r1[label], result.round2[label])
    return result


# ---------------------------------------------------------------------------
# Rendering + history
# ---------------------------------------------------------------------------

def render_report(result: CouncilResult, mode: str = "ask") -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"# TwoMinds report — {mode}", "", f"- Time: {now}", f"- Question: {result.question}", ""]
    if result.errors:
        lines.append("## Provider errors")
        for label, err in result.errors.items():
            lines.append(f"- {label}: {err}")
        lines.append("")
    lines.append("## Answers")
    for label, text in result.answers.items():
        lines += [f"### {label}", "", text, ""]
    if result.amap is not None:
        lines += ["## Agreement map", "", "```", render_map(result.amap), "```", ""]
    if result.verdict:
        lines += [f"## Judge verdict ({result.judge_label})", "", result.verdict, ""]
    return "\n".join(lines)


def render_debate_report(result: DebateResult) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"# TwoMinds report — debate", "", f"- Time: {now}", f"- Topic: {result.topic}", ""]
    if result.errors:
        lines.append("## Provider errors")
        for label, err in result.errors.items():
            lines.append(f"- {label}: {err}")
        lines.append("")
    lines.append("## Round 1 — independent answers")
    for label, text in result.round1.items():
        lines += [f"### {label}", "", text, ""]
    lines.append("## Round 2 — rebuttals / revised answers")
    for label, text in result.round2.items():
        lines += [f"### {label}", "", text, ""]
    lines.append("## Who changed their mind (heuristic)")
    lines += [f"- {c}" for c in result.changes] or ["- (none detected)"]
    lines.append("")
    return "\n".join(lines)


def save_history(markdown: str, base: Path | None = None) -> Path:
    """Save a run to .twominds/history/<timestamp>.md (never contains keys)."""
    root = (base or Path.cwd()) / ".twominds" / "history"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".md")
    path.write_text(markdown, encoding="utf-8")
    return path
