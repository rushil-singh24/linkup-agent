import json

import pytest

from linkup_agent import score
from linkup_agent.score import det_field, is_blank, page_excerpt, parse_num, score_task


@pytest.mark.parametrize("s,want", [
    ("$215.9 billion", 215.9e9), ("215,938 million", 215938e6), ("215.94B", 215.94e9),
    ("3.25%", 3.25), (130497000000, 130497000000.0), ("2.5", 2.5), ("between 1 and 2", None), (True, None),
])
def test_parse_num(s, want):
    got = parse_num(s)
    assert (got is None and want is None) or abs(got - want) < 1e-6 * max(1, abs(want))


def test_det_field_strings_and_accept():
    kf = {"value": "Dario Amodei", "accept": ["Dario"]}
    assert det_field("Dario Amodei", kf) == "correct"
    assert det_field("Dario Amodei (co-founder, CEO)", kf) == "correct"
    assert det_field("Daniela Amodei", kf) is None  # never marks wrong; the judge decides
    assert det_field(None, kf) == "missing"
    assert det_field("", kf) == "missing"


def test_det_field_accents_and_word_boundary():
    assert det_field("Alex Norstrom", {"value": "Alex Norström"}) == "correct"
    assert det_field("20255", {"value": "2025"}) is None


def test_det_field_numbers_tolerance():
    kf = {"value": 215938000000}
    assert det_field("$215.938 billion", kf) == "correct"
    assert det_field("$215.9 billion", kf) == "correct"  # 0.02% off, inside the 0.1% tolerance
    assert det_field("$260 billion", kf) is None


def test_det_field_list_requires_all():
    kf = {"value": ["Alex Norström", "Gustav Söderström"]}
    assert det_field("co-CEOs Alex Norstrom and Gustav Soderstrom", kf) == "correct"
    assert det_field("Alex Norstrom", kf) is None


def test_is_blank():
    assert is_blank(None) and is_blank("") and is_blank("null") and is_blank([]) and not is_blank(0)


def test_page_excerpt_finds_value():
    text = "intro " * 500 + "Total revenue was $215,938 million in fiscal 2026." + " tail" * 500
    ex, found = page_excerpt(text, 215938000000)
    assert found and "215,938" in ex


class StubJudge:
    def __init__(self, label="incorrect"):
        self.calls, self.label = [], label

    def __call__(self, provider, system, prompt, schema):
        self.calls.append(prompt)
        if "items" in schema["properties"]:
            return {"items": [{"item": "a", "unmet": [], "valid": True}, {"item": "b", "unmet": ["x"], "valid": False}]}, {"model_version": "stub"}
        return {"label": self.label, "reason": "stub"}, {"model_version": "stub"}


def _task(kt="exact", answer_key=None, **kw):
    return {"id": "t", "category": "c", "task": "Q?", "key": {"key_type": kt, "answer_key": answer_key or {}, **kw}}


def test_score_task_deterministic_skips_judge(monkeypatch):
    j = StubJudge()
    monkeypatch.setattr(score, "judge_json", j)
    t = _task(answer_key={"ceo": {"value": "Dario Amodei"}})
    s = score_task(t, {"data": {"ceo": "Dario Amodei"}, "answer": "x", "citations": []}, support=False)
    assert s["fields"]["ceo"]["label"] == "correct" and s["task_correct"] and not j.calls


def test_score_task_inconclusive_goes_to_judge(monkeypatch):
    j = StubJudge("partial")
    monkeypatch.setattr(score, "judge_json", j)
    t = _task(answer_key={"ceo": {"value": "Dario Amodei"}})
    s = score_task(t, {"data": {"ceo": "Daniela"}, "answer": "x", "citations": []}, support=False)
    assert s["fields"]["ceo"]["label"] == "partial" and s["task_score"] == 0.5 and len(j.calls) == 1
    assert "<candidate>" in j.calls[0] and "linkup" not in j.calls[0].lower() and "exa" not in j.calls[0].lower()


def test_score_task_abstain(monkeypatch):
    j = StubJudge("incorrect")
    monkeypatch.setattr(score, "judge_json", j)
    t = _task("abstain", {"x": {"value": None}})
    assert score_task(t, {"data": {"x": None}, "unanswerable": True, "answer": "not public"}, support=False)["task_correct"]
    s = score_task(t, {"data": {"x": "42"}, "answer": "42"}, support=False)
    assert s["hallucinated"] and not s["task_correct"]


def test_score_task_rubric(monkeypatch):
    monkeypatch.setattr(score, "judge_json", StubJudge())
    monkeypatch.setattr(score, "neutral_fetch", lambda u: None)
    t = {"id": "l", "category": "listbuild", "task": "Find 5 things", "key": {"key_type": "rubric", "criteria": ["c"]}}
    s = score_task(t, {"data": {"things": [{"n": "a"}, {"n": "b"}]}, "citations": []})
    assert s["rubric"]["valid"] == 1 and s["task_score"] == 0.2


def test_score_task_enrichment_rows_use_judge(monkeypatch):
    j = StubJudge("correct")
    monkeypatch.setattr(score, "judge_json", j)
    t = _task(answer_key={}, rows=[{"input": {"company": "A"}, "answer_key": {"ceo": {"value": "X"}}},
                                   {"input": {"company": "B"}, "answer_key": {"ceo": {"value": "Y"}}}])
    s = score_task(t, {"data": {"rows": []}, "answer": "x"}, support=False)
    assert set(s["fields"]) == {"rows.0.ceo", "rows.1.ceo"} and len(j.calls) == 2 and '"company": "A"' in j.calls[0]


def test_judge_error_leaves_task_unscored(monkeypatch):
    def boom(*a, **k):
        raise score.JudgeError("503")
    monkeypatch.setattr(score, "judge_json", boom)
    t = _task(answer_key={"ceo": {"value": "Dario Amodei"}})
    s = score_task(t, {"data": {"ceo": "Someone"}, "answer": "x"}, support=False)
    assert s["task_score"] is None and s["judge_errors"]


def test_support_unfetchable_excluded(monkeypatch):
    monkeypatch.setattr(score, "judge_json", StubJudge())
    monkeypatch.setattr(score, "neutral_fetch", lambda u: None)
    t = _task(answer_key={"ceo": {"value": "Dario Amodei"}})
    s = score_task(t, {"data": {"ceo": "Dario Amodei"}, "answer": "x",
                       "citations": [{"field": "ceo", "url": "https://a"}]})
    assert s["support"]["ceo"]["n_fetched"] == 0 and s["support"]["ceo"]["supported"] is None


def test_blind_text_strips_agent_tells():
    s = "Revenue was $5B [S3] per the filing (E1, E2) [P4]; see [10-K](https://sec.gov/x) and https://a.b/c."
    out = score.blind_text(s)
    assert "[S3]" not in out and "E1" not in out and "[P4]" not in out and "http" not in out and "10-K" in out


def test_candidate_view_identical_shape_for_both_agents():
    lk = score.candidate_view({"data": {"a": 1}, "answer": "x [E1]", "unanswerable": True, "agent": "linkup"})
    ex = score.candidate_view({"data": {"a": 1}, "answer": "x", "unanswerable": None, "agent": "exa"})
    assert lk == ex == {"structured": {"a": 1}, "prose": "x"}


def test_gemini_schema_drops_additional_properties():
    from linkup_agent.judge import _to_gemini_schema
    g = _to_gemini_schema(score.CORRECTNESS_SCHEMA)
    assert "additionalProperties" not in g and g["type"] == "OBJECT"


def test_page_excerpt_fraction_rates():
    text = "nav " * 3000 + "decided to maintain the target range for the federal funds rate at 3-3/4 to 4 percent." + " x" * 100
    ex, found = page_excerpt(text, "3.75% to 4.00%")
    assert found and "3-3/4 to 4 percent" in ex


def test_item_excerpt_finds_items_deep_in_listing_pages():
    page = "menu " * 2000 + "Acme AI raised a $20M Series A in March 2026." + " filler" * 2000
    needles = score._item_needles([{"name": "Acme AI", "amount": "$20M", "cto": "Jane Doe"},
                                   {"title": "Paper X", "arxiv_id": "2601.00001"}])
    assert needles[0] == "Acme AI" and "Jane Doe" in needles and "2601.00001" in needles and "$20M" not in needles
    ex = score.item_excerpt(page, needles)
    assert "$20M Series A in March 2026" in ex and len(ex) <= 2500 and ex.startswith("menu")
    assert score.item_excerpt("no match here " * 300, ["Zzz"]).startswith("no match")


def test_crashed_run_on_trap_is_missing_not_declined(monkeypatch):
    monkeypatch.setattr(score, "judge_json", StubJudge("incorrect"))
    t = _task("abstain", {"x": {"value": None}})
    s = score_task(t, {"data": None, "answer": "", "unanswerable": False}, support=False)
    assert s["fields"]["x"]["label"] == "missing" and not s["task_correct"] and not s["hallucinated"]
    assert score_task(t, {"data": {"x": None}, "answer": "Not public."}, support=False)["task_correct"]
