"""The agreement map: a rule-based (heuristic) comparison of AI answers.

No extra AI call is made here. The method, honestly:

1. **Numbers** — every number (with an optional unit) is extracted together
   with a short context window (the words just before it). Numbers are grouped
   by ``(context key, unit)``:

   - the same value showing up in >= 2 answers under the same key -> AGREED
   - different values under the same key in different answers   -> CONFLICT

2. **Conclusions** — lines that look like conclusions (they contain words
   such as "conclusion", "verdict", "should", "recommend", "in summary",
   "kết luận", "nên") plus the first line of the final paragraph of each
   answer are collected per answer.

3. **Stance conflicts** — for a small set of topic words, if one answer's
   conclusion affirms and another's negates (simple keyword/negation
   matching), the topic is flagged as a stance conflict.

This is a heuristic, not semantic understanding. It is good at catching the
most dangerous failure mode — two AIs stating different *numbers* for the
same thing — and it says so in every report it produces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Number extraction
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(%|percent|ms|s|sec|seconds|minutes|hours|days|mb|gb|tb|kb|"
    r"usd|eur|vnd|dollars?|tokens?|x|rpm|hp|nm|°c|°f)?",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "about", "around", "roughly", "approximately",
    "là", "khoảng", "đến", "và", "của", "cho", "với", "thì",
}


@dataclass
class NumberFact:
    provider: str
    value: float
    raw: str            # as written, e.g. "1,250 ms"
    unit: str
    context_key: str    # last meaningful word before the number
    context: str        # short snippet for display


def _context_key(text_before: str) -> str:
    words = re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*", text_before.lower())
    for word in reversed(words):
        if word not in _STOPWORDS and len(word) > 1:
            return word
    return ""


def extract_numbers(provider: str, text: str) -> list[NumberFact]:
    facts: list[NumberFact] = []
    for match in _NUMBER_RE.finditer(text):
        raw_num, unit = match.group(1), (match.group(2) or "").lower()
        try:
            value = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        before = text[max(0, match.start() - 60):match.start()]
        facts.append(NumberFact(
            provider=provider,
            value=value,
            raw=match.group(0).strip(),
            unit=unit,
            context_key=_context_key(before),
            context=" ".join(before.split()[-8:]),
        ))
    return facts


# ---------------------------------------------------------------------------
# Conclusion extraction
# ---------------------------------------------------------------------------

_CONCLUSION_HINTS = (
    "conclusion", "verdict", "in summary", "to summarize", "overall",
    "should", "recommend", "kết luận", "tóm lại", "nên ", "phán quyết",
)


def extract_conclusions(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    found: list[str] = []
    for ln in lines:
        low = ln.lower()
        if any(hint in low for hint in _CONCLUSION_HINTS):
            found.append(ln.lstrip("#-* ").strip())
    if lines:
        # The first line of the final paragraph counts as a conclusion too.
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if paragraphs:
            last_first = paragraphs[-1].splitlines()[0].strip().lstrip("#-* ").strip()
            if last_first and last_first not in found:
                found.append(last_first)
    # De-duplicate, keep order, cap the list.
    seen: set[str] = set()
    out: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out[:5]


# ---------------------------------------------------------------------------
# Stance conflicts (very small keyword heuristic)
# ---------------------------------------------------------------------------

_TOPICS = {
    "safe": ("safe", "unsafe", "an toàn", "nguy hiểm"),
    "recommend": ("recommend", "khuyên dùng", "không khuyên"),
    "possible": ("possible", "impossible", "có thể", "không thể"),
}
_NEGATIONS = ("not ", "no ", "never", "n't", "không", "chưa", "đừng", "unsafe", "impossible")


def _stance(conclusion_text: str, topic_words: tuple[str, ...]) -> str | None:
    low = conclusion_text.lower()
    if not any(w in low for w in topic_words):
        return None
    return "negated" if any(n in low for n in _NEGATIONS) else "affirmed"


# ---------------------------------------------------------------------------
# The map itself
# ---------------------------------------------------------------------------

@dataclass
class AgreementMap:
    agreed: list[str] = field(default_factory=list)        # display lines
    conflicts: list[str] = field(default_factory=list)     # display lines
    conclusions: dict[str, list[str]] = field(default_factory=dict)

    @property
    def has_conflicts(self) -> bool:
        return bool(self.conflicts)


def build_agreement_map(answers: dict[str, str]) -> AgreementMap:
    """Compare ``{provider_label: answer_text}`` and build the map."""
    result = AgreementMap()

    # Conclusions per provider.
    for label, text in answers.items():
        result.conclusions[label] = extract_conclusions(text)

    # Numbers grouped by (context key, unit).
    groups: dict[tuple[str, str], dict[str, list[NumberFact]]] = {}
    for label, text in answers.items():
        for fact in extract_numbers(label, text):
            if not fact.context_key:
                continue
            groups.setdefault((fact.context_key, fact.unit), {}).setdefault(label, []).append(fact)

    for (key, unit), per_provider in sorted(groups.items()):
        if len(per_provider) < 2:
            continue  # only one AI mentioned it: nothing to compare
        values = {label: {f.value for f in facts} for label, facts in per_provider.items()}
        all_values: set[float] = set().union(*values.values())
        unit_txt = f" {unit}" if unit else ""
        if len(all_values) == 1:
            value = next(iter(all_values))
            who = ", ".join(sorted(per_provider))
            result.agreed.append(f"'{key}': {value:g}{unit_txt} — stated by {who}")
        else:
            detail = "; ".join(
                f"{label} says {sorted(v)}" for label, v in sorted(values.items())
            )
            result.conflicts.append(f"'{key}'{unit_txt}: numbers disagree — {detail}")

    # Stance conflicts on conclusions.
    for topic, words in _TOPICS.items():
        stances = {}
        for label, concls in result.conclusions.items():
            joined = " ".join(concls)
            stance = _stance(joined, words)
            if stance:
                stances[label] = stance
        if len(set(stances.values())) > 1:
            detail = ", ".join(f"{k} {v}" for k, v in sorted(stances.items()))
            result.conflicts.append(f"stance on '{topic}': {detail}")

    return result


def render_map(amap: AgreementMap) -> str:
    lines = ["AGREEMENT MAP (rule-based heuristic — not a semantic judgement)"]
    lines.append("")
    lines.append("AGREED:")
    if amap.agreed:
        lines += [f"  + {item}" for item in amap.agreed]
    else:
        lines.append("  (no shared figures found)")
    lines.append("")
    lines.append("CONFLICTS — the places to distrust:")
    if amap.conflicts:
        lines += [f"  ! {item}" for item in amap.conflicts]
    else:
        lines.append("  (no conflicts detected by the heuristic)")
    lines.append("")
    lines.append("CONCLUSIONS PER PROVIDER:")
    for label, concls in amap.conclusions.items():
        lines.append(f"  [{label}]")
        for c in concls:
            lines.append(f"    - {c}")
    return "\n".join(lines)
