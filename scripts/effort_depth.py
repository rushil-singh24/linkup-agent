"""Measured research depth per effort level, straight from results/bench/*/results.jsonl (no API calls, no cost).

    uv run python scripts/effort_depth.py

Prints, for the 20 tasks that every arm below covers (bench.HIGH_SUBSET):
  - average searches, fetches, cost and latency per arm
  - for arms run with the depth floors: how many runs met the floor, were repaired, or had it waived
  - a judge-free accuracy LOWER BOUND: a task counts only if every field matches its key deterministically
    (exact/abstain tasks; list-rubric tasks need an LLM judge and are excluded). Anything the deterministic check
    cannot decide counts as not-correct, so this understates accuracy, but it is the same rule for every arm.
"""

import gzip
import json
import statistics as st

from linkup_agent.bench import BENCH_DIR, HIGH_SUBSET, load_bench_tasks
from linkup_agent.score import det_field, field_value, is_blank

ARMS = [  # (level, label, arm directory)
    # v4 = v3 + depth floors. Low has no v3 run (Haiku never hit the v3 fix), so its baseline is the original run.
    ("low", "before floors", "linkup-low"),
    ("low", "v4 (floors)", "linkup-low-floor"),
    ("medium", "v3 (before floors)", "linkup-medium-v3"),
    ("medium", "v4 (floors)", "linkup-medium-floor"),
    ("high", "before floors", "linkup-high"),
]


def load(arm: str) -> dict[str, dict]:
    rows = [json.loads(l) for l in (BENCH_DIR / arm / "results.jsonl").read_text().splitlines() if l.strip()]
    return {r["task_id"]: r["record"] for r in rows if r.get("record")}  # last row per task wins


def det_correct(task: dict, rec: dict) -> bool | None:
    key = task["key"]
    if key["key_type"] == "rubric" or key.get("rows"):
        return None
    ok = True
    for f, kf in key["answer_key"].items():
        value = field_value(rec.get("data"), f)
        if key["key_type"] == "abstain":
            ok &= is_blank(value)
        else:
            ok &= det_field(value, kf) == "correct"
    return ok


def depth_flags(arm: str) -> dict:
    met = repaired = 0
    waived: dict[str, int] = {}
    n = 0
    for p in (BENCH_DIR / arm / "traces").glob("*.json.gz"):
        tr = json.loads(gzip.open(p).read()).get("raw", {}).get("trace", {})
        d = tr.get("depth")
        if not d:
            continue
        n += 1
        met += bool(d["met"])
        repaired += tr.get("repairs", 0) > 0
        if d["waived"]:
            waived[d["waived"]] = waived.get(d["waived"], 0) + 1
    return {"runs": n, "met": met, "repaired": repaired, "waived": waived}


def main() -> None:
    tasks = {t["id"]: t for t in load_bench_tasks()}
    ids = [i for i in HIGH_SUBSET]
    print(f"Tasks: the {len(ids)} in bench.HIGH_SUBSET (every arm below ran all of them)\n")
    print("| Level | Arm | n | Avg searches | Avg fetches | Avg cost | p50 latency | Det. correct (lower bound) |")
    print("|---|---|---|---|---|---|---|---|")
    for level, label, arm in ARMS:
        R = load(arm)
        rows = [R[i] for i in ids if i in R]
        det = [det_correct(tasks[i], R[i]) for i in ids if i in R]
        det = [d for d in det if d is not None]
        print(f"| {level} | {label} (`{arm}`) | {len(rows)} | {st.mean(r['n_searches'] for r in rows):.2f} | "
              f"{st.mean(r['n_fetches'] for r in rows):.2f} | ${st.mean(r['cost_usd'] for r in rows):.3f} | "
              f"{st.median(r['latency_s'] for r in rows):.1f}s | {sum(det)}/{len(det)} |")
    print()
    for _, _, arm in ARMS:
        f = depth_flags(arm)
        if f["runs"]:
            print(f"{arm}: floor met in {f['met']}/{f['runs']} runs, {f['repaired']} needed a repair, waived: {f['waived'] or 'none'}")
    print()
    print("Before floors, all 64 tasks (the cached baseline runs):")
    for level, arm in (("low", "linkup-low"), ("medium", "linkup-medium-v3")):
        rows = list(load(arm).values())
        print(f"  {level}: n={len(rows)} searches {st.mean(r['n_searches'] for r in rows):.2f} "
              f"fetches {st.mean(r['n_fetches'] for r in rows):.2f}")


if __name__ == "__main__":
    main()
