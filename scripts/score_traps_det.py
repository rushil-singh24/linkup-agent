"""Score the trap sets with the deterministic scorer (no LLM calls, no network) and compare to the stored Claude labels.

    uv run python scripts/score_traps_det.py
"""

import json

from linkup_agent.bench import BENCH_DIR, load_bench_tasks
from linkup_agent.score_traps import score_trap_task

ARMS = ["linkup-low-traps2", "linkup-medium-traps2", "exa-low-traps2", "exa-medium-traps2", "exa-medium-traps2-nullhint"]


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def main() -> None:
    tasks = {t["id"]: t for t in load_bench_tasks(tasks_file="tasks_traps2.jsonl")}
    tot = agree = 0
    print("| Arm | n | Hallucinated (det.) | Hallucinated or hedged (det., strict) | Hallucinated (Claude) | Controls correct (det.) | Mean score (det.) | Mean score (Claude) | Labels agree |")
    print("|---|---|---|---|---|---|---|---|---|")
    disagreements = []
    for arm in ARMS:
        recs = {r["task_id"]: r["record"] for r in rows(BENCH_DIR / arm / "results.jsonl") if r.get("record")}
        claude = {r["task_id"]: r for r in rows(BENCH_DIR / arm / "scores_claude.jsonl")}
        det = {i: score_trap_task(tasks[i], rec) for i, rec in recs.items()}
        traps = [i for i in det if tasks[i]["key"]["key_type"] == "abstain"]
        h_det = sum(det[i]["hallucinated"] for i in traps)
        h_strict = sum(any(v["label"] in ("incorrect", "partial") for v in det[i]["fields"].values()) for i in traps)
        ctl = [i for i in det if tasks[i]["key"]["key_type"] == "exact"]
        ctl_ok = sum(det[i]["task_correct"] for i in ctl)
        h_cl = f"{sum(bool(claude[i].get('hallucinated')) for i in traps if i in claude)}/{len(traps)}" if claude else "n/a"
        n_agree = n = 0
        for i, d in det.items():
            c = claude.get(i)
            if not c:
                continue
            for f, v in d["fields"].items():
                n += 1
                same = c["fields"][f]["label"] == v["label"]
                n_agree += same
                if not same:
                    disagreements.append((arm, i, f, v["label"], v["how"], c["fields"][f]["label"], v["value"]))
        tot += n
        agree += n_agree
        m = lambda xs: sum(xs) / len(xs)
        cl_mean = [claude[i]["task_score"] for i in det if i in claude and claude[i]["task_score"] is not None]
        cl_txt = f"{m(cl_mean):.3f}" if cl_mean else "n/a"
        agree_txt = f"{n_agree}/{n}" if n else "n/a"
        print(f"| {arm} | {len(det)} | {h_det}/{len(traps)} | {h_strict}/{len(traps)} | {h_cl} | {ctl_ok}/{len(ctl)} | "
              f"{m([d['task_score'] for d in det.values()]):.3f} | {cl_txt} | {agree_txt} |")
    print(f"\nOverall label agreement with the Claude judge: {agree}/{tot} ({agree / tot:.0%})")
    for arm, i, f, mine, how, theirs, value in disagreements:
        print(f"  DISAGREE {arm} {i}.{f}: deterministic={mine} ({how}), claude={theirs}, value={json.dumps(value, ensure_ascii=False)[:90]}")


if __name__ == "__main__":
    main()
