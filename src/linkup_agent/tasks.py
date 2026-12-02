"""Benchmark task loading. CSV columns: id, category, task, output_fields (comma-separated)."""

from __future__ import annotations

import csv
from pathlib import Path

from .cache import REPO_ROOT

BENCH_DIR = REPO_ROOT / "benchmarks"


def schema_for(fields: list[str]) -> dict:
    """Every field required; value may be a string, a number, or null (null = not found)."""
    return {"type": "object",
            "properties": {f: {"type": ["string", "number", "null"]} for f in fields},
            "required": fields}


def load_tasks(name: str = "sample_30.csv") -> list[dict]:
    rows = []
    with open(BENCH_DIR / name, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fields = [x.strip() for x in r["output_fields"].split(",") if x.strip()]
            rows.append({"id": r["id"], "category": r["category"], "task": r["task"], "fields": fields,
                         "schema": schema_for(fields)})
    return rows
