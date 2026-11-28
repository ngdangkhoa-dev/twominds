"""Provider adapters for TwoMinds.

Every provider is called through :func:`http_post_json`, a single thin wrapper
around ``urllib.request``. Tests monkeypatch that one function, so no test ever
touches the real network.

API keys are read from environment variables only. Keys are never stored,
never written to disk and never logged.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field

# Groq's edge rejects unusual User-Agent strings with a 403, so browser-style
# tools must present a normal browser UA. We use the same UA everywhere.
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_BASE = "https://api.groq.com/openai/v1"


class ProviderError(Exception):
    """Raised when a provider call fails (HTTP error, bad payload, timeout)."""


def http_post_json(url: str, headers: dict, payload: dict, timeout: float = 120.0) -> dict:
    """POST ``payload`` as JSON and return the decoded JSON response.

    This is the ONLY network function in the package. Tests replace it.
    """
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", BROWSER_UA)
    for key, value in headers.items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - real network only
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise ProviderError(f"HTTP {exc.code} from provider: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:  # pragma: no cover
        raise ProviderError(f"network error calling provider: {exc}") from exc


@dataclass
class Provider:
    """One configured AI provider."""

    name: str                       # "gemini" | "groq" | "openai-compat" | custom label
    kind: str                       # "gemini" | "openai"  (wire protocol)
    model: str
    api_key: str = field(repr=False, default="")
    base_url: str = ""              # for openai-compatible endpoints
    label: str = ""                 # display label, defaults to "name/model"

    def display(self) -> str:
        return self.label or f"{self.name}/{self.model}"

    def chat(self, prompt: str, system: str | None = None) -> str:
        if self.kind == "gemini":
            return self._chat_gemini(prompt, system)
        return self._chat_openai(prompt, system)

    # -- Gemini native API -------------------------------------------------
    def _chat_gemini(self, prompt: str, system: str | None) -> str:
        url = f"{GEMINI_BASE}/models/{self.model}:generateContent"
        payload: dict = {"contents": [{"parts": [{"text": prompt}]}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        resp = http_post_json(url, {"x-goog-api-key": self.api_key}, payload)
        try:
            parts = resp["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected Gemini response shape: {exc}") from exc
        if not text:
            raise ProviderError("Gemini returned an empty answer")
        return text

    # -- OpenAI-compatible chat completions --------------------------------
    def _chat_openai(self, prompt: str, system: str | None) -> str:
        base = (self.base_url or GROQ_BASE).rstrip("/")
        url = f"{base}/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = http_post_json(url, headers, payload)
        try:
            text = resp["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected chat-completions response shape: {exc}") from exc
        if not text:
            raise ProviderError("provider returned an empty answer")
        return text


# ---------------------------------------------------------------------------
# Provider construction from config + environment
# ---------------------------------------------------------------------------

DEFAULTS = {
    "gemini": {"model": "gemini-flash-lite-latest", "env": "GEMINI_API_KEY"},
    "groq": {"model": "openai/gpt-oss-120b", "env": "GROQ_API_KEY"},
    "openai-compat": {"model": "", "env": "TWOMINDS_COMPAT_API_KEY"},
}


def build_providers(config: dict) -> tuple[list[Provider], list[str]]:
    """Build the provider list from a parsed config dict.

    Returns ``(providers, warnings)``. A provider whose API key is missing is
    skipped and produces a human-readable warning instead of a crash.
    """
    providers: list[Provider] = []
    warnings: list[str] = []
    cfg_providers = (config or {}).get("providers", {})

    for name in ("gemini", "groq", "openai-compat"):
        spec = cfg_providers.get(name)
        if spec is None:
            enabled = name in ("gemini", "groq")  # sensible defaults
            spec = {}
        else:
            enabled = spec.get("enabled", True)
        if not enabled:
            continue

        env_name = spec.get("env", DEFAULTS[name]["env"])
        api_key = os.environ.get(env_name, "").strip()
        if not api_key:
            warnings.append(
                f"provider '{name}' skipped: environment variable {env_name} is not set"
            )
            continue

        if name == "gemini":
            providers.append(Provider(
                name=name, kind="gemini",
                model=spec.get("model", DEFAULTS["gemini"]["model"]),
                api_key=api_key,
            ))
        elif name == "groq":
            providers.append(Provider(
                name=name, kind="openai",
                model=spec.get("model", DEFAULTS["groq"]["model"]),
                api_key=api_key, base_url=GROQ_BASE,
            ))
        else:  # openai-compat
            base_url = spec.get("base_url") or os.environ.get("TWOMINDS_COMPAT_BASE_URL", "")
            model = spec.get("model") or os.environ.get("TWOMINDS_COMPAT_MODEL", "")
            if not base_url or not model:
                warnings.append(
                    "provider 'openai-compat' skipped: base_url and model are required "
                    "(twominds.toml or TWOMINDS_COMPAT_BASE_URL / TWOMINDS_COMPAT_MODEL)"
                )
                continue
            providers.append(Provider(
                name=name, kind="openai", model=model,
                api_key=api_key, base_url=base_url,
            ))
    return providers, warnings
