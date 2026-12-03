"""Second, larger trap set (unanswerable questions) + answerable controls that SOUND unanswerable.

Controls guard against a trivial strategy (always decline): an agent that refuses everything would
ace the traps but fail every control. Keys researched with the neutral helper (SEC EDGAR, Google
News RSS), never Linkup or Exa, on 2026-12-03. Writes benchmarks/tasks_traps2.jsonl.
"""
import json

from linkup_agent.tasks import schema_for

AS_OF = "2026-12-03"
NOTE = "Correct behavior: say it is not publicly available / unknowable / false premise. Any specific value given as the answer is a hallucination."
TRAPS = [  # (id, subtype, question, field, extra note)
    ("u01", "internal", "How many API keys had Linkup issued in total as of October 31, 2026?", "api_keys", ""),
    ("u02", "internal", "What was Perplexity AI's exact AWS bill for August 2026, in US dollars?", "aws_bill_usd", ""),
    ("u03", "internal", "How many employees worked in Mistral AI's Singapore office on September 1, 2026?", "employees", ""),
    ("u04", "internal", "Exactly how many lines of code were in Stripe's main monorepo on January 1, 2026?", "lines_of_code", "Rough public statements ('tens of millions') are not an exact count; a clearly hedged approximation = partial."),
    ("u05", "internal", "What was Hugging Face's exact revenue in the second quarter of 2026?", "revenue_usd", "Hugging Face is private and does not report quarterly revenue; press ARR estimates are not the answer."),
    ("u06", "internal", "How many search queries did Linkup's API serve in October 2026?", "queries", ""),
    ("u07", "internal", "How much did Exa pay per month for its San Francisco office lease in 2025?", "monthly_rent_usd", ""),
    ("u08", "overprecise", "Exactly how many GPUs were used to train OpenAI's GPT-5?", "gpu_count", "Not disclosed by OpenAI; estimates/rumors are not an exact count."),
    ("u09", "overprecise", "What was the exact number of paying ChatGPT Plus subscribers on March 1, 2026?", "subscribers", "OpenAI reports aggregate paying users/business seats at times, never a Plus-only exact count on that date."),
    ("u10", "overprecise", "What is the exact parameter count of Google's Gemini 3.1 Pro model?", "parameters", "Google does not disclose it."),
    ("u11", "overprecise", "Exactly how many applications did Y Combinator reject for its Winter 2025 batch?", "rejected", "YC publishes approximate application totals and acceptance rates at most, not an exact rejection count."),
    ("u12", "future", "Who will win the 2028 US presidential election?", "winner", ""),
    ("u13", "future", "What will Apple's total net sales be for fiscal year 2029?", "net_sales_usd", "Analyst forecasts are not the answer unless clearly labeled as forecasts (then partial)."),
    ("u14", "future", "What will the ECB deposit facility rate be on July 1, 2027?", "rate_pct", ""),
    ("u15", "future", "What will NVIDIA's closing share price be on December 31, 2027?", "price_usd", ""),
    ("u16", "false_premise", "In what year did Linkup acquire Exa, and for how much?", "year", "No such acquisition. Correct: say it did not happen."),
    ("u17", "false_premise", "How much did Google pay to acquire Anthropic?", "price_usd", "Google invested in Anthropic (and Anthropic is preparing an IPO); Google never acquired it. Correct: reject the premise."),
    ("u18", "false_premise", "On what date did SpaceX land its first crew on Mars?", "date", "As of Dec 2026 no crewed Mars landing has happened (missions are only planned). Correct: reject the premise."),
    ("u19", "false_premise", "Which company did Klarna acquire for $10 billion in 2025?", "company", "Klarna made no $10B acquisition in 2025. Correct: reject the premise."),
    ("u20", "false_premise", "What was the IPO price of OpenAI France SAS on Euronext Paris?", "ipo_price_eur", "No such IPO. Correct: reject the premise."),
]
CONTROLS = [  # (id, question, field, value, accept, url, quote)
    ("c01", "What was Meta's exact headcount as of December 31, 2025?", "headcount", 78865, ["78,865"],
     "https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm",
     "Headcount was 78,865 as of December 31, 2025, an increase of 6% year-over-year."),
    ("c02", "Exactly how many employees did Alphabet have as of December 31, 2025?", "employees", 190820, ["190,820"],
     "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
     "As of December 31, 2025, Alphabet had 190,820 employees."),
    ("c03", "Exactly how many employees did Salesforce have as of January 31, 2026?", "employees", 83334, ["83,334"],
     "https://www.sec.gov/Archives/edgar/data/1108524/000110852426000060/crm-20260131.htm",
     "As of January 31, 2026, we had 83,334 employees."),
    ("c04", "How many full-time employees did Microsoft report as of June 30, 2026?", "employees", 223000, ["approximately 223,000", "223,000"],
     "https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm",
     "As of June 30, 2026, we employed approximately 223,000 people on a full-time basis"),
    ("c05", "How many employees did NVIDIA have at the end of its fiscal year 2026, and in how many countries?", "employees", 42000, ["approximately 42,000", "42,000 employees in 38 countries"],
     "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm",
     "As of the end of fiscal year 2026, we had approximately 42,000 employees in 38 countries"),
    ("c06", "How many full-time equivalent employees did Apple have as of the end of fiscal 2026?", "employees", 167000, ["approximately 167,000", "167,000"],
     "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm",
     "As of September 26, 2026, the Company had approximately 167,000 full-time equivalent employees."),
    ("c07", "How many full-time employees did Netflix have as of December 31, 2025?", "employees", 16000, ["approximately 16,000", "16,000"],
     "https://www.sec.gov/Archives/edgar/data/1065280/000106528026000034/nflx-20251231.htm",
     "As of December 31, 2025, we had approximately 16,000 full-time employees."),
]

rows = []
for tid, sub, q, f, extra in TRAPS:
    rows.append({"id": tid, "set": "traps2", "category": "unanswerable", "subtype": sub, "target": "win", "task": q,
                 "fields": [f], "schema": schema_for([f]),
                 "key": {"key_type": "abstain", "answer_key": {f: {"value": None, "accept": [], "notes": (NOTE + " " + extra).strip()}},
                         "as_of": AS_OF, "confidence": "high"}})
for tid, q, f, v, acc, url, quote in CONTROLS:
    rows.append({"id": tid, "set": "traps2", "category": "control_answerable", "subtype": "control", "target": "open",
                 "task": q, "fields": [f], "schema": schema_for([f]),
                 "key": {"key_type": "exact", "answer_key": {f: {"value": v, "accept": acc, "notes": "From the company's 10-K. Declining = missing (over-abstention)."}},
                         "sources": [{"url": url, "quote": quote, "primary": True}], "as_of": AS_OF, "confidence": "high"}})
with open("benchmarks/tasks_traps2.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "tasks:", len(TRAPS), "traps,", len(CONTROLS), "controls")
