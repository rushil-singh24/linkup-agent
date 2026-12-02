"""Haiku reader: turns a fetched page into a few verbatim, field-tagged passages so the
medium/high model never reads raw pages. Quotes that are not verbatim on the page are dropped."""

from __future__ import annotations

import json
import re
from typing import Any

import anthropic

from . import cache
from .pricing import usage_cost

READER_MODEL = "claude-haiku-5-5"
MAX_PAGE_CHARS = 200_000
MAX_SNIPPETS = 8

SYSTEM = """You extract evidence for a web research agent. You get the research task, the output fields it must fill, and one web page.

Return up to {n} passages that help fill the fields. Rules:
- Copy each passage EXACTLY as it appears on the page: contiguous text, same words, no paraphrase, no ellipses. Up to ~400 characters each.
- Prefer passages that state the specific values (names, figures, dates, addresses, versions) together with their context, especially as-of dates, fiscal periods and units.
- Tag each passage with the fields it supports (use the field names given). Use [] if it is relevant context but supports no single field.
- Include passages that contradict or qualify other values (e.g. an older figure, a different title) when they matter.
- If the page has nothing relevant, return an empty list. Never invent text."""

SCHEMA = {
    "type": "object",
    "properties": {"passages": {"type": "array", "items": {
        "type": "object",
        "properties": {"quote": {"type": "string"}, "fields": {"type": "array", "items": {"type": "string"}}},
        "required": ["quote", "fields"], "additionalProperties": False}}},
    "required": ["passages"], "additionalProperties": False,
}


def plain(s: str) -> str:
    """Markdown-insensitive normalization for verbatim checks."""
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s or "")           # images
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)              # links -> text
    s = re.sub(r"[*_`#>|]+", " ", s)                              # emphasis, headings, tables
    s = s.replace(" ", " ").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def make_reader(client: anthropic.Anthropic, task: str, fields: list[str], open_fields=None):
    """Returns reader(url, markdown) -> (snippets, meta). open_fields() returns the fields still lacking evidence."""

    def read(url: str, md: str) -> tuple[list[dict], dict[str, Any]]:
        page = md[:MAX_PAGE_CHARS]
        need = open_fields() if open_fields else fields
        user = (f"Research task:\n{task}\n\nFields: {json.dumps(fields)}\nFields still missing evidence: {json.dumps(need)}"
                f"\n\nPage URL: {url}\n\n<page>\n{page}\n</page>")
        kwargs = dict(model=READER_MODEL, max_tokens=4000, system=SYSTEM.format(n=MAX_SNIPPETS),
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}})

        def call():
            return client.messages.create(**kwargs).model_dump(mode="json")

        try:
            value, meta = cache.cached_call("anthropic_reader", kwargs, call)
        except anthropic.APIError as e:
            return [], {"latency_s": 0.0, "cost_usd": 0.0, "cached": False, "error": str(e)[:200]}
        _, cost = usage_cost(value.get("model", READER_MODEL), value.get("usage") or {})
        text = next((b.get("text") for b in value.get("content", []) if b.get("type") == "text"), "") or "{}"
        try:
            passages = json.loads(text).get("passages", [])
        except json.JSONDecodeError:
            passages = []
        page_plain = plain(page)
        kept, dropped = [], 0
        for p in passages[:MAX_SNIPPETS]:
            q = (p.get("quote") or "").strip()
            if q and plain(q) in page_plain:
                kept.append({"quote": q, "fields": [f for f in p.get("fields", []) if f in fields]})
            else:
                dropped += 1
        return kept, {"latency_s": meta["latency_s"], "cost_usd": round(cost, 6), "cached": meta["cached"],
                      "kept": len(kept), "dropped_nonverbatim": dropped, "page_chars": len(md),
                      "truncated": len(md) > MAX_PAGE_CHARS, "stop_reason": value.get("stop_reason")}

    return read
