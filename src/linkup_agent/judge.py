"""LLM judges for scoring. Claude Sonnet is the primary judge. It is the same model family as the agent
under test, so (1) it is blind: it never sees which agent answered, and the candidate view is scrubbed of
agent tells; (2) Gemini (a different family) re-judges a sample, paced to stay inside free-tier limits,
and the agreement rate between the two judges is reported.

Both return parsed JSON matching a schema and are cached like every other call, so re-scoring is free
and deterministic. Judge spend is tracked in results/judge_spend.jsonl.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from dotenv import load_dotenv

from . import cache
from .cache import REPO_ROOT
from .pricing import usage_cost

load_dotenv(REPO_ROOT / ".env")

GEMINI_MODEL = os.environ.get("JUDGE_GEMINI_MODEL", "gemini-3.5-flash")
CLAUDE_MODEL = os.environ.get("JUDGE_CLAUDE_MODEL", "claude-sonnet-5-5")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SPEND_LOG = REPO_ROOT / "results" / "judge_spend.jsonl"
_lock = threading.Lock()
_gemini_sem = threading.Semaphore(int(os.environ.get("JUDGE_GEMINI_CONCURRENCY", "1")))
# free tier: space requests out (seconds between request starts, across threads)
GEMINI_MIN_INTERVAL_S = float(os.environ.get("JUDGE_GEMINI_MIN_INTERVAL_S", "8"))
_pace = {"next": 0.0}


def _gemini_pace() -> None:
    with _lock:
        now = time.monotonic()
        wait = max(0.0, _pace["next"] - now)
        _pace["next"] = max(now, _pace["next"]) + GEMINI_MIN_INTERVAL_S
    if wait:
        time.sleep(wait)


class JudgeError(RuntimeError):
    pass


def _log(provider: str, model: str, usage: dict, cost: float | None) -> None:
    SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock, SPEND_LOG.open("a") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "provider": provider, "model": model,
                            "usage": usage, "cost_usd": cost}) + "\n")


def _to_gemini_schema(s: Any) -> Any:
    """JSON-schema subset -> Gemini responseSchema (uppercase types, nullable instead of type lists)."""
    if isinstance(s, dict):
        out: dict[str, Any] = {}
        for k, v in s.items():
            if k == "type":
                if isinstance(v, list):
                    non_null = [t for t in v if t != "null"]
                    out["type"] = non_null[0].upper()
                    if "null" in v:
                        out["nullable"] = True
                else:
                    out["type"] = v.upper()
            elif k == "additionalProperties":
                continue
            else:
                out[k] = _to_gemini_schema(v)
        return out
    if isinstance(s, list):
        return [_to_gemini_schema(x) for x in s]
    return s


def gemini_json(system: str, prompt: str, schema: dict, model: str | None = None,
                max_attempts: int = 8) -> tuple[dict, dict]:
    model = model or GEMINI_MODEL
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json",
                             "responseSchema": _to_gemini_schema(schema), "temperature": 0},
    }
    key = os.environ.get("GEMINI_API_KEY", "")

    def call():
        last = None
        for attempt in range(max_attempts):
            with _gemini_sem:
                _gemini_pace()
                try:
                    r = httpx.post(GEMINI_URL.format(model=model), headers={"x-goog-api-key": key},
                                   json=body, timeout=float(os.environ.get("JUDGE_TIMEOUT_S", "90")))
                except httpx.HTTPError as e:
                    last = f"transport: {e}"
                    r = None
            if r is not None and r.status_code == 200:
                j = r.json()
                parts = (j.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    last = f"bad json: {text[:200]}"
                    continue
                _log("gemini", model, j.get("usageMetadata") or {}, None)
                return {"parsed": parsed, "model_version": j.get("modelVersion"), "usage": j.get("usageMetadata")}
            if r is not None:
                last = f"{r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
            print(f"[judge] gemini retry {attempt + 1}/{max_attempts}: {(last or '')[:160]}", file=sys.stderr)
            backoff = 65 if (last or "").startswith("429") else min(60, 2 ** attempt)  # per-minute quota resets
            time.sleep(backoff + random.random())
        raise JudgeError(f"gemini {model} failed: {last}")

    value, meta = cache.cached_call("judge_gemini", {"model": model, "body": body}, call)
    return value["parsed"], dict(meta, model_version=value.get("model_version"))


_claude = None


def claude_json(system: str, prompt: str, schema: dict, model: str | None = None) -> tuple[dict, dict]:
    import anthropic
    from .spend import record_anthropic

    global _claude
    _claude = _claude or anthropic.Anthropic()
    model = model or CLAUDE_MODEL
    kwargs = {"model": model, "max_tokens": 4000, "system": system,
              "messages": [{"role": "user", "content": prompt}],
              "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}}}

    def call():
        m = _claude.messages.create(**kwargs)
        text = "".join(b.text for b in m.content if b.type == "text")
        _, cost = usage_cost(model, m.usage)
        record_anthropic(cost)
        _log("anthropic", model, m.usage.model_dump(), cost)
        return {"parsed": json.loads(text), "model_version": m.model}

    value, meta = cache.cached_call("judge_claude", kwargs, call)
    return value["parsed"], dict(meta, model_version=value.get("model_version"))


def judge_json(provider: str, system: str, prompt: str, schema: dict) -> tuple[dict, dict]:
    if provider == "gemini":
        return gemini_json(system, prompt, schema)
    if provider == "claude":
        return claude_json(system, prompt, schema)
    raise ValueError(provider)
