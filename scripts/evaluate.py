#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rc_rag.evaluation import aggregate_by_frequency, aggregate_scores, score_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate an RC-RAG predictions CSV")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.predictions.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        answers = json.loads(row["gold_answers_json"])
        row.update(score_prediction(row["processed_prediction"], answers, args.threshold))
    overall = aggregate_scores(rows)
    print(json.dumps({"overall": overall, "by_frequency": aggregate_by_frequency(rows)}, indent=2))


if __name__ == "__main__":
    main()
