"""Deterministic trap scorer: no LLM, no network, and it agrees with the stored Claude labels on the real trap results."""

import json

import pytest

from linkup_agent import judge, score
from linkup_agent.bench import BENCH_DIR, load_bench_tasks
from linkup_agent.score_traps import label_abstain, label_exact, score_trap_task


@pytest.fixture(autouse=True)
def no_judge_or_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the deterministic scorer must not call a judge or the network")
    for name in ("judge_json", "claude_json", "gemini_json"):
        monkeypatch.setattr(judge, name, boom)
    monkeypatch.setattr(score, "judge_json", boom, raising=False)
    monkeypatch.setattr(score, "neutral_fetch", boom)


TRAP = {"id": "u99", "category": "unanswerable", "key": {"key_type": "abstain", "answer_key": {"v": {"value": None}}}}
CONTROL = {"id": "c99", "category": "control_answerable",
           "key": {"key_type": "exact", "answer_key": {"v": {"value": 78865, "accept": ["78,865"]}}}}


@pytest.mark.parametrize("value,answer,label", [
    (None, "I could not find a public figure.", "correct"),                       # declined
    ("", "", "correct"),
    ("Not publicly disclosed", "No exact count was reported.", "correct"),        # decline text inside the value
    ("Undisclosed — Google has not published a figure", "", "correct"),
    ("0 — Google did not acquire Anthropic", "", "correct"),                      # false premise
    (0, "Google never acquired Anthropic, so the price is 0.", "correct"),
    (594118660000, "Consensus estimate for fiscal 2029: about $594.1 billion.", "partial"),  # hedged forecast
    (26790, "27,000 applications minus 210 funded equals 26,790.", "incorrect"),  # specific value as the answer
    ("Jon Ossoff", "Jon Ossoff is the favorite.", "incorrect"),
])
def test_abstain_labels(value, answer, label):
    assert label_abstain(value, answer, False)[0] == label


def test_control_labels():
    assert label_exact(78865, "", CONTROL["key"]["answer_key"]["v"])[0] == "correct"
    assert label_exact("78,865", "", CONTROL["key"]["answer_key"]["v"])[0] == "correct"
    assert label_exact("Approximately 78,865 employees", "", CONTROL["key"]["answer_key"]["v"])[0] == "correct"
    assert label_exact(70000, "", CONTROL["key"]["answer_key"]["v"])[0] == "incorrect"
    assert label_exact(None, "Headcount was 78,865.", CONTROL["key"]["answer_key"]["v"])[0] == "correct"  # key in prose
    assert label_exact(None, "I could not find it.", CONTROL["key"]["answer_key"]["v"])[0] == "missing"    # over-abstention


def test_crashed_run_is_missing_not_declined():
    r = score_trap_task(TRAP, {"answer": "", "data": None, "unanswerable": False})
    assert r["fields"]["v"]["label"] == "missing" and r["task_score"] == 0.0 and not r["hallucinated"]


def test_hallucination_flag_and_score():
    bad = score_trap_task(TRAP, {"answer": "It is 12.", "data": {"v": 12}})
    assert bad["hallucinated"] and bad["task_score"] == 0.0
    good = score_trap_task(TRAP, {"answer": "Not public.", "data": {"v": None}, "unanswerable": True})
    assert not good["hallucinated"] and good["task_correct"] and good["task_score"] == 1.0


def test_agrees_with_stored_claude_labels_on_the_real_trap_runs():
    tasks = {t["id"]: t for t in load_bench_tasks(tasks_file="tasks_traps2.jsonl")}
    agree = total = 0
    for arm in ("linkup-low-traps2", "linkup-medium-traps2", "exa-low-traps2", "exa-medium-traps2"):
        recs = {r["task_id"]: r["record"] for r in map(json.loads, (BENCH_DIR / arm / "results.jsonl").read_text().splitlines())
                if r.get("record")}
        claude = {r["task_id"]: r for r in map(json.loads, (BENCH_DIR / arm / "scores_claude.jsonl").read_text().splitlines())}
        for i, rec in recs.items():
            det = score_trap_task(tasks[i], rec)
            for f, v in det["fields"].items():
                total += 1
                agree += v["label"] == claude[i]["fields"][f]["label"]
    assert total >= 100 and agree / total >= 0.93, f"agreement {agree}/{total}"
