"""Measure natural (uncapped) cost/latency per effort to tune search/fetch limits under the Exa-price cap.

    uv run python scripts/measure_cost.py --effort medium --ids 2,10,15
Writes results/measure/<effort>.jsonl (full results incl. traces) and prints a summary.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from linkup_agent.agent import COST_CAP, SOFT_FRACTION, run_agent
from linkup_agent.cache import REPO_ROOT
from linkup_agent.tasks import load_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--effort", required=True)
ap.add_argument("--ids", required=True)
ap.add_argument("--parallel", type=int, default=4)
a = ap.parse_args()

ids = a.ids.split(",")
tasks = [t for t in load_tasks() if t["id"] in ids]


def one(t):
    try:
        r = run_agent(t["task"], a.effort, t["schema"], cost_cap=100.0)  # cap lifted: measure natural spend
        return t, r, None
    except Exception as e:
        return t, None, repr(e)


out = REPO_ROOT / "results" / "measure" / f"{a.effort}.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
cap = COST_CAP[a.effort]
with ThreadPoolExecutor(a.parallel) as ex, out.open("a") as f:
    print(f"{'id':>3} {'cost':>8} {'llm':>8} {'reader':>7} {'linkup':>7} {'lat_s':>6} {'turns':>5} {'srch':>4} {'fetch':>5} {'stop':<14} {'vs_cap':>6}  data")
    for t, r, err in ex.map(one, tasks):
        if err:
            print(f"{t['id']:>3} ERROR {err[:150]}")
            continue
        f.write(json.dumps({"task": t, "result": r}, default=str) + "\n")
        tr = r["trace"]; c = tr["cost_usd"]
        flag = "OVER" if c["total"] > cap else ("soft" if c["total"] > SOFT_FRACTION * cap else "")
        print(f"{t['id']:>3} {c['total']:>8.4f} {c['llm']:>8.4f} {c.get('reader', 0):>7.4f} {c['linkup']:>7.3f} {tr['latency_s']:>6.1f} {tr['turns']:>5} "
              f"{tr['n_searches']:>4} {tr['n_fetches']:>5} {tr['stop']:<14} {flag:>6}  {json.dumps(r['data'], ensure_ascii=False)[:90]}")
