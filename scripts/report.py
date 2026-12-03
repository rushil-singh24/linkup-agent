"""Aggregate scored arms into the comparison tables.

    uv run python scripts/report.py [--provider claude] [--out results/report]
Writes <out>.md and <out>.json.
"""
import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from linkup_agent.bench import ARMS, arm_dir, load_bench_tasks, load_results
from linkup_agent.cache import REPO_ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--provider", default="claude")
ap.add_argument("--out", default=str(REPO_ROOT / "results" / "report"))
a = ap.parse_args()
rng = random.Random(0)
TASKS = {t["id"]: t for t in load_bench_tasks()}


def scores(arm):
    p = arm_dir(arm) / f"scores_{a.provider}.jsonl"
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            s = json.loads(l)
            out[s["task_id"]] = s
    return out


def boot_ci(xs, n=2000):
    if len(xs) < 2:
        return (None, None)
    ms = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def arm_metrics(arm, ids=None):
    S = scores(arm)
    R = {r["task_id"]: r for r in load_results(arm)}
    ids = [i for i in (ids or S) if i in S and i in R]
    if not ids:
        return None
    ts = [S[i]["task_score"] for i in ids]
    lo, hi = boot_ci(ts)
    ans_tasks = [i for i in ids if S[i]["key_type"] == "exact"]
    fields = [f for i in ans_tasks for f in S[i]["fields"].values()]
    traps = [i for i in ids if S[i]["key_type"] == "abstain"]
    sup = [v["supported"] for i in ids for v in S[i]["support"].values() if v["supported"] is not None]
    cov = [R[i]["record"].get("checks", {}).get("field_citation_rate") for i in ids]
    cov = [c for c in cov if c is not None]
    lat = [R[i]["record"]["latency_s"] for i in ids if R[i]["record"].get("latency_s") is not None]
    cost = [R[i]["record"]["cost_usd"] for i in ids if R[i]["record"].get("cost_usd") is not None]
    correct = sum(S[i]["task_correct"] for i in ids if S[i]["task_correct"] is not None)
    cats = defaultdict(list)
    for i in ids:
        cats[S[i]["category"]].append(S[i]["task_score"])
    return {
        "n": len(ids),
        "accuracy": st.mean(ts), "accuracy_ci95": [lo, hi],
        "strict_task_correct": correct / len(ids),
        "field_answer_rate": (sum(f["label"] != "missing" for f in fields) / len(fields)) if fields else None,
        "field_correct_rate": (sum(f["label"] == "correct" for f in fields) / len(fields)) if fields else None,
        "trap_n": len(traps),
        "hallucination_rate": (sum(bool(S[i].get("hallucinated")) for i in traps) / len(traps)) if traps else None,
        "citation_coverage": st.mean(cov) if cov else None,
        "citation_support_rate": (sum(sup) / len(sup)) if sup else None, "support_checked": len(sup),
        "latency_p50": pct(lat, 0.5), "latency_p95": pct(lat, 0.95),
        "cost_mean": st.mean(cost) if cost else None,
        "cost_per_correct": (sum(cost) / correct) if correct else None,
        "by_category": {c: round(st.mean(v), 3) for c, v in sorted(cats.items())},
    }


def paired(arm_a, arm_b):
    A, B = scores(arm_a), scores(arm_b)
    common = sorted(set(A) & set(B))
    w = sum(A[i]["task_score"] > B[i]["task_score"] for i in common)
    l = sum(A[i]["task_score"] < B[i]["task_score"] for i in common)
    diffs = [A[i]["task_score"] - B[i]["task_score"] for i in common]
    lo, hi = boot_ci(diffs)
    return {"n": len(common), "win": w, "tie": len(common) - w - l, "loss": l,
            "mean_diff": st.mean(diffs) if diffs else None, "diff_ci95": [lo, hi],
            "disagreements": [i for i in common if A[i]["task_score"] != B[i]["task_score"]]}


def f(x, p=False, d=3):
    if x is None:
        return "-"
    return f"{x:.0%}" if p else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


arms = [n for n in ARMS if scores(n)]
M = {n: arm_metrics(n) for n in arms}
# matched comparison on the high subset
for n in ("linkup-high", "exa-high"):
    if n in M:
        M[n]["matched_subset"] = True

lines = ["| arm | n | accuracy (95% CI) | strict correct | field answer rate | hallucination on traps | citation coverage | citation support | latency p50 / p95 (s) | cost mean | cost / correct |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for n in arms:
    m = M[n]
    lines.append(f"| {n} | {m['n']} | {f(m['accuracy'], True)} ({f(m['accuracy_ci95'][0], True)}-{f(m['accuracy_ci95'][1], True)}) | "
                 f"{f(m['strict_task_correct'], True)} | {f(m['field_answer_rate'], True)} | "
                 f"{f(m['hallucination_rate'], True)} (n={m['trap_n']}) | {f(m['citation_coverage'], True)} | "
                 f"{f(m['citation_support_rate'], True)} (n={m['support_checked']}) | {f(m['latency_p50'], d=1)} / {f(m['latency_p95'], d=1)} | "
                 f"${f(m['cost_mean'], d=4)} | ${f(m['cost_per_correct'], d=4)} |")

pairs = {}
for eff in ("low", "medium", "high"):
    if f"linkup-{eff}" in M and f"exa-{eff}" in M:
        pairs[f"linkup-{eff} vs exa-{eff}"] = paired(f"linkup-{eff}", f"exa-{eff}")
for x, y in [("exa-low", "exa-low-rep2"), ("exa-medium", "exa-medium-rep2"),
             ("linkup-medium", "linkup-medium-nocoverage"), ("linkup-medium", "linkup-medium-noreader"),
             ("linkup-medium", "closedbook"),
             ("linkup-low-traps2", "exa-low-traps2"), ("linkup-medium-traps2", "exa-medium-traps2"),
             ("linkup-medium-v2", "exa-medium"), ("linkup-medium-v2", "linkup-medium"),
             ("linkup-medium-listmode", "exa-medium"), ("linkup-medium-listmode", "linkup-medium"),
             ("linkup-medium-listmode-lists2", "exa-medium-lists2"),
             ("linkup-medium-listmode-lists2", "linkup-medium-v2-lists2")]:
    if x in M and y in M:
        pairs[f"{x} vs {y}"] = paired(x, y)
lines += ["", "| pair | n | win / tie / loss | mean diff (95% CI) |", "|---|---|---|---|"]
for k, p in pairs.items():
    lines.append(f"| {k} | {p['n']} | {p['win']} / {p['tie']} / {p['loss']} | {f(p['mean_diff'], d=3)} "
                 f"({f(p['diff_ci95'][0], d=3)} to {f(p['diff_ci95'][1], d=3)}) |")
cats = sorted({c for m in M.values() for c in m["by_category"]})
lines += ["", "| arm | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
for n in arms:
    lines.append(f"| {n} | " + " | ".join(f(M[n]["by_category"].get(c), True) for c in cats) + " |")
md = "\n".join(lines)
Path(a.out + ".md").write_text(md + "\n")
Path(a.out + ".json").write_text(json.dumps({"arms": M, "pairs": pairs}, indent=1, default=str))
print(md)
