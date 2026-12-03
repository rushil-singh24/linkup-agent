# Answer-key errata (found after freezing; frozen keys are NOT edited)

Scores in `results/bench/*/scores_claude.jsonl` are against the frozen keys (`KEYS_FROZEN.json`,
tag `keys-frozen-v1`). Errata below are applied only in the sensitivity analysis of the report.

## Task 14: "most recent large acquisition announced by Salesforce" (found 2026-12-03)
Key: Braze (~$5.66B EV, announced 2026-10-20). But Salesforce also announced a definitive agreement
to acquire **Cresta** on **2026-11-02** (price not disclosed by Salesforce; reported ~$2.7B by The
Information and others). Verified with the neutral helper (Google News RSS; Salesforce newsroom
headline "Salesforce Signs Definitive Agreement to Acquire Cresta", 2 Nov 2026).
"Most recent large" is ambiguous (Braze is larger, Cresta is more recent): **accept either**.
Affected rows: exa-medium (0 -> 1), exa-low-rep2 (0 -> 1). No Linkup row changes.
Root cause: key research searched "Salesforce acquisition" and stopped at the largest recent deal.

## Low-confidence keys (flagged before the run)
Task 6 (Hugging Face headcount) and n23 (OpenAI CTO of Applications) were marked confidence=low
when keys were frozen. The report shows results with and without them.
