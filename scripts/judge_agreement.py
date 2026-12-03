"""Agreement between the primary judge (Claude) and the cross-check judge (Gemini) on the same rows.

    uv run python scripts/judge_agreement.py --arm linkup-medium --arm exa-medium
Compares field labels only where both judges actually judged (deterministic matches are excluded:
those never reach a judge). Prints raw agreement, Cohen's kappa, and every disagreement.
"""
import argparse
import json
from collections import Counter

from linkup_agent.bench import arm_dir

ap = argparse.ArgumentParser()
ap.add_argument("--arm", action="append", required=True)
ap.add_argument("--a", default="claude")
ap.add_argument("--b", default="gemini")
a = ap.parse_args()


def load(arm, p):
    f = arm_dir(arm) / f"scores_{p}.jsonl"
    return {json.loads(l)["task_id"]: json.loads(l) for l in f.read_text().splitlines()} if f.exists() else {}


pairs, diffs = [], []
for arm in a.arm:
    A, B = load(arm, a.a), load(arm, a.b)
    for tid in sorted(set(A) & set(B)):
        for f, fa in A[tid]["fields"].items():
            fb = B[tid]["fields"].get(f)
            if not fb or fa["how"].startswith("deterministic") or fb["how"].startswith("deterministic"):
                continue
            pairs.append((fa["label"], fb["label"]))
            if fa["label"] != fb["label"]:
                diffs.append({"arm": arm, "task": tid, "field": f, a.a: fa["label"], a.b: fb["label"],
                              "value": fa.get("value"), f"{a.a}_reason": fa.get("reason"), f"{a.b}_reason": fb.get("reason")})
        ra, rb = A[tid].get("rubric"), B[tid].get("rubric")
        if ra and rb:
            pairs.append((f"valid={ra['valid']}", f"valid={rb['valid']}"))
n = len(pairs)
agree = sum(x == y for x, y in pairs)
ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n) if n else 0
kappa = ((agree / n) - pe) / (1 - pe) if n and pe < 1 else None
print(f"judged pairs: {n}  agreement: {agree}/{n} = {agree / n:.1%}" if n else "no overlapping judged pairs")
if kappa is not None:
    print(f"Cohen's kappa: {kappa:.2f}")
for d in diffs:
    print("DIFF", json.dumps(d, ensure_ascii=False)[:600])
