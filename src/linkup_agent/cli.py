"""linkup-agent CLI.

    uv run linkup-agent "Who is the CTO of Stripe?" --effort low
    uv run linkup-agent "Who is the CEO and where is HQ?" --effort medium --schema '{"type":"object",...}'
    uv run linkup-agent "Find each company's CEO" --effort low --input rows.json --out run.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import run_agent


def _load(arg: str | None):
    if not arg:
        return None
    p = Path(arg)
    return json.loads(p.read_text()) if p.exists() else json.loads(arg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="linkup-agent", description="Research agent on Linkup /search + /fetch")
    ap.add_argument("query")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--schema", help="outputSchema as JSON string or path to a .json file")
    ap.add_argument("--input", help="input.data rows as JSON list or path to a .json file")
    ap.add_argument("--out", help="write the full result (with trace) to this file")
    a = ap.parse_args(argv)

    res = run_agent(a.query, a.effort, output_schema=_load(a.schema), input_data=_load(a.input))
    t = res["trace"]
    print(json.dumps({k: res[k] for k in ("answer", "data", "citations", "confidence", "unanswerable")}, indent=2))
    print(f"\n[{a.effort} | {res['model']}] {t['latency_s']}s | searches={t['n_searches']} fetches={t['n_fetches']} "
          f"| tokens={t['tokens']} | cost=${t['cost_usd']['total']:.4f} "
          f"(llm ${t['cost_usd']['llm']:.4f} + linkup ${t['cost_usd']['linkup']:.4f})", file=sys.stderr)
    for w in t.get("warnings", []):
        print(f"  warning: {w}", file=sys.stderr)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
