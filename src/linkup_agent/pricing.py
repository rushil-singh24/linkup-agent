"""Claude token pricing ($ per 1M tokens) and usage -> cost."""

from __future__ import annotations

from typing import Any

# input, output, cache read, cache write (5-min, 1.25x input)
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
}


def usage_cost(model: str, u: Any) -> tuple[dict, float]:
    get = (lambda k: (u.get(k) if isinstance(u, dict) else getattr(u, k, 0)) or 0)
    inp, out, cr, cw = get("input_tokens"), get("output_tokens"), get("cache_read_input_tokens"), get("cache_creation_input_tokens")
    p = PRICES.get(model, PRICES["claude-opus-5-5"])
    cost = (inp * p[0] + out * p[1] + cr * p[2] + cw * p[3]) / 1e6
    return {"input": inp, "output": out, "cache_read": cr, "cache_write": cw}, cost
