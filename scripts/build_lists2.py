"""Second list-building set (8 tasks), written after the diagnosis and BEFORE running list mode on it,
so list mode is not tuned to l01-l05. Rubric-scored (criteria per item), like l01-l05.
Writes benchmarks/tasks_lists2.jsonl."""
import json

TASKS = [
    ("m01", "Find 5 open-weight large language models released in 2026 with more than 100 billion total parameters. "
            "For each give the model name, the organization, the total parameter count and the release month.",
     "models", 5, ["open weights are publicly downloadable", "released in calendar year 2026",
                   "more than 100B total parameters", "organization is correct", "parameter count matches the cited source"]),
    ("m02", "List 5 French startups that announced a Series B or later funding round in 2026, with the round, amount and lead investor.",
     "companies", 5, ["headquartered in France", "round is Series B or later", "announced in calendar year 2026",
                      "amount and lead investor match the cited source"]),
    ("m03", "Find 5 companies that announced layoffs of at least 500 employees in October or November 2026, with the number of jobs cut and the announcement date.",
     "companies", 5, ["layoff announced in October or November 2026", "at least 500 jobs", "number and date match the cited source"]),
    ("m04", "Find 5 acquisitions of AI startups announced in 2026 by publicly listed companies, with the acquirer, the target and the price if disclosed.",
     "acquisitions", 5, ["target is an AI startup", "acquirer is publicly listed", "announced in calendar year 2026",
                         "acquirer/target/price match the cited source (price may be 'undisclosed')"]),
    ("m05", "Find 4 new metro, tram or light-rail lines (or line extensions) that opened to passengers in European cities in 2026, with the city, line name and opening date.",
     "lines", 4, ["in a European city", "opened to passengers in calendar year 2026 (not just announced)", "city, line and date match the cited source"]),
    ("m06", "Find 5 arXiv papers posted in 2026 about evaluating retrieval-augmented generation (RAG) systems, with title and arXiv ID.",
     "papers", 5, ["paper is about evaluating RAG systems (benchmarks, metrics or evaluation methods)", "posted to arXiv in 2026",
                   "arXiv ID matches the title"]),
    ("m07", "List 5 open-source projects on GitHub for building AI agents that have more than 20,000 stars, with the repository URL and approximate star count.",
     "projects", 5, ["project is a framework or library for building AI agents", "open source with a public GitHub repo",
                     "more than 20,000 stars", "repository URL is the official repo"]),
    ("m08", "Name 5 people who were appointed CEO of a Fortune 500 company in 2026, with the company and the date the appointment took effect or was announced.",
     "appointments", 5, ["company is in the Fortune 500", "person was appointed CEO (not interim, not another role)",
                         "appointment announced or effective in calendar year 2026", "person, company and date match the cited source"]),
]
with open("benchmarks/tasks_lists2.jsonl", "w") as f:
    for tid, task, field, n, crit in TASKS:
        f.write(json.dumps({"id": tid, "set": "lists2", "category": "listbuild", "target": "lose", "task": task,
                            "fields": [field],
                            "schema": {"type": "object", "properties": {field: {"type": "array", "maxItems": n, "items": {"type": "object"}}},
                                       "required": [field]},
                            "key": {"key_type": "rubric", "criteria": crit, "as_of": "2026-12-03"}}, ensure_ascii=False) + "\n")
print(len(TASKS), "list tasks")
