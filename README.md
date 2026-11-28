# TwoMinds — AI Council

**One question. Several AIs. A map of where they agree — and where they don't.**

Asking one AI a question gives you one confident answer. It might be right.
It might be a hallucinated number delivered with total certainty, and you
have no way to tell the difference.

TwoMinds convenes a small **council** instead: your question goes to several
AI providers **in parallel** (using *your own* API keys), their answers are
compared by a rule-based **agreement map** that flags exactly where the AIs
disagree — different figures for the same thing are the places you should
distrust — and an optional **judge** AI synthesises a final verdict with a
confidence level. You stop trusting blindly and start *seeing* the consensus.

```
                        ┌──────────────┐
                    ┌──▶│  Gemini      │──┐
                    │   └──────────────┘  │
  your question ────┤   ┌──────────────┐  ├──▶ agreement map ──▶ (optional)
        (parallel)  ├──▶│  Groq        │──┤    agreed / conflict    JUDGE
                    │   └──────────────┘  │         + verdict &
                    │   ┌──────────────┐  │           confidence
                    └──▶│  OpenRouter… │──┘
                        └──────────────┘
```

## Features

- **Council ask** — one question, every configured provider answers in parallel.
- **Agreement map** — rule-based comparison (no extra AI call): shared figures
  are listed as *agreed*; clashing figures for the same quantity are flagged
  as *conflicts*; conclusion lines are collected per provider; simple stance
  conflicts (affirmed vs negated) are flagged too.
- **Judge mode** — `--judge <provider>` hands all answers to one provider with
  a judge prompt: common ground, disagreements, verdict, and a
  low/medium/high confidence with a reason.
- **Council code review** — `twominds review <file|dir>` (or `--diff` for a
  git diff) sends code to the council with a review prompt and maps where the
  reviewers agree about a bug.
- **Debate mode** — two rounds: independent answers, then each AI reads the
  other's answer and must rebut or revise. TwoMinds reports who changed their
  mind, and on what.
- **Local web UI** — `twominds serve` starts a dependency-free web page
  (stdlib `http.server`): dark UI, answer cards side by side, conflicts
  highlighted, ask/debate switch.
- **History** — every run is saved to `.twominds/history/<timestamp>.md`.
  Questions and answers only — **API keys are never stored or logged**.
- **Zero dependencies.** Pure Python standard library. Keys come from
  environment variables, never from config files.

## Quickstart

```bash
pip install git+https://github.com/ngdangkhoa-dev/twominds.git
# or, from a clone:
pip install .

export GEMINI_API_KEY="..."   # your own key
export GROQ_API_KEY="..."     # your own key

twominds ask "Is a 250 ms API latency acceptable for a checkout page?"
twominds ask "How much RAM does this workload need?" --judge gemini --report council.md
twominds review src/ --judge groq
twominds debate "Should a small team adopt microservices?"
twominds serve                # web UI on http://127.0.0.1:8765
```

A provider whose key is missing is skipped with a clear warning — the council
runs with whoever showed up (it needs at least two to be a council).

### Providers

| Provider | Wire format | Key env var | Default model |
|---|---|---|---|
| `gemini` | Google Gemini native (`x-goog-api-key`) | `GEMINI_API_KEY` | `gemini-flash-lite-latest` |
| `groq` | OpenAI-compatible | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| `openai-compat` | OpenAI-compatible, custom base URL (OpenRouter etc.) | `TWOMINDS_COMPAT_API_KEY` (+ `TWOMINDS_COMPAT_BASE_URL`, `TWOMINDS_COMPAT_MODEL`) | — |

Optional `twominds.toml` in the working directory selects providers/models;
CLI flags override it. Run `twominds init-config` for an example. Keys never
go in the file — environment only.

## Web UI

`twominds serve` (default `127.0.0.1:8765`) serves a single self-contained
page — no framework, no CDN, nothing external:

> 📷 **Screenshot note (honest):** the build environment for this release had
> no screenshot tooling permitted for local pages, so no screenshot is
> embedded here rather than faking one. The exact HTML the server returns is
> saved at [`docs/web-ui-home.html`](docs/web-ui-home.html) — open it in any
> browser to see the real layout, or just run `twominds serve`.

## How the agreement map works (heuristic, honestly)

The map is **rule-based, not semantic**. It does not "understand" the answers:

1. **Numbers** — every number (with optional unit) is extracted with a short
   context window (the words just before it). Grouped by *(context word,
   unit)*: same value in ≥2 answers → **agreed**; different values → **conflict**.
2. **Conclusions** — lines containing conclusion markers ("conclusion",
   "verdict", "should", "recommend", "kết luận", …) plus the first line of
   each answer's final paragraph.
3. **Stance** — for a few topics (safe / recommend / possible), an affirmed
   conclusion in one answer and a negated one in another is flagged.

That is genuinely useful for the most dangerous failure mode — two AIs
stating different numbers for the same thing — and genuinely limited
everywhere else. Every report says so, in those words.

## Offline demo (no keys, no network)

```bash
python examples/demo_stub.py
```

Runs the real council code against two scripted fake AIs: one pair that
disagrees on a latency figure (conflict detected), one pair that agrees on a
timeout (agreement detected), and a judge verdict over the disagreement.

## Roadmap

TwoMinds is the flagship of a small family of vibe-coding tools by K-tech.
Already out: [BossEye](https://github.com/ngdangkhoa-dev/bosseyes) (visual
acceptance gate), UndoAI, AIReview, ContextMeter, Checkpoint. Planned
siblings: **LawSync** (portable rulebooks for AI assistants), **ClaimCheck**
(make an AI prove "done" with re-run evidence), **AgentBoard** (watch many
AI teams work in parallel).

## Tiếng Việt

TwoMinds là "hội đồng AI": một câu hỏi được gửi song song cho nhiều AI bằng
chính API key của bạn, các câu trả lời được đối chiếu bằng **bản đồ đồng
thuận** — chỗ nào các AI lệch nhau (nhất là lệch số liệu) là chỗ phải ngờ —
và một AI trọng tài có thể tổng hợp phán quyết cuối kèm mức tin cậy. Có đủ 3
chế độ hỏi / review code / tranh biện 2 vòng, giao diện web nội bộ
(`twominds serve`), và lịch sử chạy lưu ở `.twominds/history/` — không bao
giờ lưu key. Chạy thử không cần key: `python examples/demo_stub.py`.

## License

MIT © 2026 Nguyen Dang Khoa / K-tech
