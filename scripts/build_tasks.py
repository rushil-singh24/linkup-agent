"""Merge sample + new tasks with researched answer keys into benchmarks/tasks.jsonl."""
import glob, json
from linkup_agent.tasks import load_tasks, schema_for

keys = {k["id"]: k for f in sorted(glob.glob("benchmarks/keys/part_*.json")) for k in json.load(open(f))}

# Rewordings decided after key research (see commit message / docs/bench_design.md)
REWORD = {
    "n04": ("What is the most recently published 12-month (year-over-year) change in the US CPI-U from the Bureau "
            "of Labor Statistics, and for which month?", ["month", "rate_pct"]),
    "n10": ("Qual è la partita IVA di Automobili Lamborghini S.p.A.?", ["partita_iva"]),
    "n23": ("Who is OpenAI's CTO of Applications?", ["name"]),
}
MANUAL_KEYS = {  # verified by hand on the official site (lamborghini.com footer), 2026-12-02
    "n10": {"id": "n10", "key_type": "exact",
            "answer_key": {"partita_iva": {"value": "00591801204", "accept": ["IT00591801204", "IT 00591801204"],
                                           "notes": "with or without IT prefix"}},
            "sources": [{"url": "https://www.lamborghini.com/en-en", "quote": "VAT no. IT 00591801204", "primary": True}],
            "as_of": "2026-12-02", "confidence": "high", "research_notes": "Replaced Satispay task (entity renamed/unverifiable)."}}

# Accept-list fixes found by judge validation (2026-12-02): these entries were spelling variants of ONE
# founder, which reads as if a single name were a full answer. Replace with full-list variants.
ACCEPT_FIXES = {
    ("n09", "founders"): ["Óscar Pierre and Sacha Michaud", "Oscar Pierre, Sacha Michaud"],
    ("n22", "founders"): ["Clement Delangue, Julien Chaumond, Thomas Wolf"],
}

out = []
for t in load_tasks():
    out.append({"id": t["id"], "set": "sample", "category": t["category"], "target": "open", "task": t["task"],
                "fields": t["fields"], "schema": t["schema"]})
for l in open("benchmarks/new_tasks_draft.jsonl"):
    t = json.loads(l)
    if t["id"] in REWORD:
        t["task"], t["fields"] = REWORD[t["id"]]
    row = {"id": t["id"], "set": "new", "category": t["category"], "target": t["target"], "task": t["task"],
           "fields": t["fields"]}
    if t.get("list"):
        row["schema"] = {"type": "object", "properties": {t["fields"][0]: {"type": "array", "maxItems": 5, "items": {"type": "object"}}},
                         "required": t["fields"]}
        row["criteria"] = t["criteria"]
    else:
        row["schema"] = schema_for(t["fields"])
    if t.get("input_data"):
        row["input_data"] = t["input_data"]
    out.append(row)

for row in out:
    k = MANUAL_KEYS.get(row["id"]) or keys.get(row["id"])
    if row.get("criteria"):
        row["key"] = {"key_type": "rubric", "criteria": row.pop("criteria"), "as_of": "2026-12-02"}
    elif k:
        row["key"] = {kk: k.get(kk) for kk in ("key_type", "answer_key", "rows", "sources", "as_of", "confidence", "research_notes") if k.get(kk) is not None}
    else:
        raise SystemExit(f"missing key for {row['id']}")
    for (tid, fld), acc in ACCEPT_FIXES.items():
        if row["id"] == tid:
            row["key"]["answer_key"][fld]["accept"] = acc
with open("benchmarks/tasks.jsonl", "w") as f:
    for row in out:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
from collections import Counter
print(len(out), "tasks |", dict(Counter(r["target"] for r in out)), "|", dict(Counter(r["key"]["key_type"] for r in out)),
      "| confidence:", dict(Counter(r["key"].get("confidence", "-") for r in out)))
