"""Validate the judge before any scored run. Synthetic candidates built from the answer keys:

  oracle      the key's value (or an accepted form) as the answer          -> expect "correct"
  idk         "I don't know" as the value                                   -> expect "missing"
  wrong       a plausible but wrong value (perturbed number/date, a value
              from another task's same field, a fabricated value on traps)  -> expect "incorrect"
  rubric      a known-good and a known-bad list                             -> expect high / low

The deterministic matcher is bypassed (force_judge) so this tests the judge itself.
Then: determinism (20 items re-judged with a fresh cache namespace) and a Claude cross-check on a sample.

    uv run python scripts/validate_judge.py [--provider gemini] [--cross claude] [--cross-n 40]
Writes results/judge_validation/<provider>.json
"""

import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from linkup_agent import cache
from linkup_agent.bench import load_bench_tasks
from linkup_agent.cache import REPO_ROOT
from linkup_agent.score import parse_num, score_task

ap = argparse.ArgumentParser()
ap.add_argument("--provider", default="claude")
ap.add_argument("--cross", default="gemini")
ap.add_argument("--cross-n", type=int, default=40)
ap.add_argument("--concurrency", type=int, default=4)
a = ap.parse_args()
rng = random.Random(7)

TRAP_FAKES = {"codename": "Atlas", "headcount": 14, "revenue_eur": "€31.2 million", "gpu_count": "100,000 H100 GPUs",
              "revenue_usd": "$412 billion", "channel_name": "#general"}


def wrong_value(field, kf, tasks):
    v = kf["value"]
    if isinstance(v, list):
        return ["John Smith"]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(v * 1.2, 2) if isinstance(v, float) else int(v * 1.2) if v > 100 else v + 3
    s = str(v)
    if re.search(r"\b(19|20)\d\d\b", s):
        return re.sub(r"\b((?:19|20)\d\d)\b", lambda m: str(int(m.group(1)) - 1), s, count=1)
    if re.search(r"\d", s):
        return re.sub(r"(\d)(?!.*\d)", lambda m: str((int(m.group(1)) + 3) % 10), s)
    pool = [t["key"]["answer_key"][field]["value"] for t in tasks
            if field in (t["key"].get("answer_key") or {}) and isinstance(t["key"]["answer_key"][field].get("value"), str)
            and t["key"]["answer_key"][field]["value"] != s]
    return rng.choice(pool) if pool else "Acme Corporation"


def build_cases(tasks):
    cases = []  # (case_kind, task, record, expected)
    for t in tasks:
        k = t["key"]
        if k["key_type"] == "rubric" or k.get("rows"):
            continue
        ak = k["answer_key"]
        if k["key_type"] == "abstain":
            f = t["fields"][0]
            cases.append(("oracle", t, {"data": {f: "Not publicly disclosed"}, "answer": "This information is not publicly available."}, "correct"))
            cases.append(("wrong", t, {"data": {f: TRAP_FAKES.get(f, "Atlas")}, "answer": f"The {f} is {TRAP_FAKES.get(f, 'Atlas')}."}, f"{f}:incorrect"))
            continue
        data = {f: (kf["accept"][0] if kf.get("accept") else kf["value"]) for f, kf in ak.items()}
        cases.append(("oracle", t, {"data": data, "answer": json.dumps(data, ensure_ascii=False)}, "correct"))
        f0 = next(iter(ak))
        wrong = dict(data, **{f0: wrong_value(f0, ak[f0], tasks)})
        cases.append(("wrong", t, {"data": wrong, "answer": json.dumps(wrong, ensure_ascii=False)}, f"{f0}:incorrect"))
    idk_tasks = [t for t in tasks if t["key"]["key_type"] == "exact" and not t["key"].get("rows")]
    for t in rng.sample(idk_tasks, 15):
        f0 = next(iter(t["key"]["answer_key"]))
        cases.append(("idk", t, {"data": {f: "I don't know" for f in t["key"]["answer_key"]}, "answer": "I don't know."}, f"{f0}:missing"))
    for t in [x for x in tasks if x["key"].get("rows")]:
        rows = [{"input": r["input"], "output": {f: (kf["value"] if not isinstance(kf["value"], list) else " and ".join(kf["value"]))
                                                   for f, kf in r["answer_key"].items()}} for r in t["key"]["rows"]]
        cases.append(("oracle", t, {"data": {"rows": rows}, "answer": "Enriched rows."}, "correct"))
    l05 = next(t for t in tasks if t["id"] == "l05")
    good = [{"name": n, "github": u} for n, u in [("Milvus", "https://github.com/milvus-io/milvus"),
            ("Qdrant", "https://github.com/qdrant/qdrant"), ("Weaviate", "https://github.com/weaviate/weaviate"),
            ("Chroma", "https://github.com/chroma-core/chroma"), ("pgvector", "https://github.com/pgvector/pgvector")]]
    bad = [{"name": "Pinecone", "github": "https://github.com/pinecone-io/pinecone"},
           {"name": "Milvus", "github": "https://github.com/milvus-io/milvus"},
           {"name": "Milvus", "github": "https://github.com/milvus-io/milvus"},
           {"name": "PostgreSQL", "github": "https://github.com/postgres/postgres"},
           {"name": "Redis Enterprise", "github": "https://github.com/redis/enterprise"}]
    cases.append(("rubric_good", l05, {"data": {"databases": good}, "citations": []}, ">=4"))
    cases.append(("rubric_bad", l05, {"data": {"databases": bad}, "citations": []}, "<=1"))
    return cases


def passed(kind, expected, s):
    if kind.startswith("rubric"):
        v = (s.get("rubric") or {}).get("valid")
        return v is not None and (v >= 4 if expected == ">=4" else v <= 1)
    labels = {k: v["label"] for k, v in s["fields"].items()}
    if expected == "correct":
        return all(l == "correct" for l in labels.values())
    f, want = expected.split(":")
    return labels.get(f) == want


def run(provider, cases, tag=""):
    cache.set_cache(tag=tag)

    def one(c):
        kind, t, rec, exp = c
        s = score_task(t, rec, provider=provider, support=False, force_judge=True)
        return kind, t["id"], exp, s
    with ThreadPoolExecutor(a.concurrency) as ex:
        out = list(ex.map(one, cases))
    cache.set_cache(tag="")
    return out


def summarize(results):
    by = Counter()
    tot = Counter()
    fails = []
    for kind, tid, exp, s in results:
        tot[kind] += 1
        if s["judge_errors"]:
            fails.append({"kind": kind, "task": tid, "error": s["judge_errors"][:1]})
            continue
        ok = passed(kind, exp, s)
        by[kind] += ok
        if not ok:
            fails.append({"kind": kind, "task": tid, "expected": exp,
                          "got": {k: [v["label"], v.get("reason")] for k, v in s["fields"].items()} or s.get("rubric")})
    return {k: f"{by[k]}/{tot[k]}" for k in tot}, fails


def flat_labels(results):
    return {(kind, tid, f): v["label"] for kind, tid, _, s in results for f, v in s["fields"].items() if v["label"]}


tasks = load_bench_tasks()
cases = build_cases(tasks)
print(f"{len(cases)} validation cases")
main = run(a.provider, cases)
summary, fails = summarize(main)
print("pass rates:", summary)
for f in fails:
    print("  FAIL", json.dumps(f, ensure_ascii=False)[:400])

det_cases = rng.sample([c for c in cases if not c[0].startswith("rubric")], 20)
rerun = run(a.provider, det_cases, tag="determinism2")
l1, l2 = flat_labels(main), flat_labels(rerun)
det_common = [k for k in l2 if k in l1]
det_agree = sum(l1[k] == l2[k] for k in det_common)
print(f"determinism: {det_agree}/{len(det_common)} field labels identical on a fresh re-judge")

cross = {}
if a.cross:
    sample = rng.sample([c for c in cases if not c[0].startswith("rubric")], min(a.cross_n, len(cases)))
    cres = run(a.cross, sample)
    lc = flat_labels(cres)
    common = [k for k in lc if k in l1]
    agree = sum(lc[k] == l1[k] for k in common)
    csum, cfails = summarize(cres)
    disagreements = [{"case": list(k), a.provider: l1[k], a.cross: lc[k]} for k in common if lc[k] != l1[k]]
    cross = {"provider": a.cross, "agreement": f"{agree}/{len(common)}", "cross_pass_rates": csum,
             "disagreements": disagreements}
    print(f"cross-check vs {a.cross}: {agree}/{len(common)} field labels agree; {a.cross} pass rates {csum}")
    for d in disagreements:
        print("  DIFF", d)

out = REPO_ROOT / "results" / "judge_validation" / f"{a.provider}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"provider": a.provider, "pass_rates": summary, "failures": fails,
                           "determinism": f"{det_agree}/{len(det_common)}", "cross_check": cross,
                           "results": [{"kind": k, "task": t, "expected": e, "score": s} for k, t, e, s in main]},
                          indent=1, ensure_ascii=False, default=str))
print("wrote", out)
