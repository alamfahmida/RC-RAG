#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from rc_rag.io import iter_jsonl, read_json


ROOT = Path(__file__).resolve().parents[1]
RELEASES = {
    "malt": {
        "count": 1000,
        "dataset": ROOT / "data/malt/test.jsonl",
        "retrieval": ROOT / "artifacts/retrieval/malt_rrf_k0.jsonl.gz",
        "summaries": [
            ROOT / "artifacts/summaries/malt_top10.json",
            ROOT / "artifacts/summaries/malt_top20.json",
        ],
    },
    "wikidata5m": {
        "count": 1500,
        "dataset": ROOT / "data/wikidata5m/test.jsonl",
        "retrieval": ROOT / "artifacts/retrieval/wikidata5m_rrf_k0.jsonl.gz",
        "summaries": [
            ROOT / "artifacts/summaries/wikidata5m_top10.json",
            ROOT / "artifacts/summaries/wikidata5m_top20.json",
        ],
    },
}


def main() -> None:
    for name, paths in RELEASES.items():
        dataset = list(iter_jsonl(paths["dataset"]))
        retrieval = list(iter_jsonl(paths["retrieval"]))
        expected = paths["count"]
        if len(dataset) != expected or len(retrieval) != expected:
            raise ValueError(f"{name}: expected {expected} aligned examples")
        for index, (example, retrieval_row) in enumerate(
            zip(dataset, retrieval, strict=True)
        ):
            if example["entity1"] != retrieval_row["entity"]:
                raise ValueError(f"{name}: entity mismatch at row {index}")
            if example["relation"] != retrieval_row["relation"]:
                raise ValueError(f"{name}: relation mismatch at row {index}")
            if len(retrieval_row.get("fused_ctxs", [])) < 10:
                raise ValueError(f"{name}: fewer than 10 fused passages at row {index}")
        for summary_path in paths["summaries"]:
            summaries = read_json(summary_path)
            if len(summaries) != expected:
                raise ValueError(f"{name}: incomplete summary cache {summary_path.name}")
            for index, example in enumerate(dataset):
                summary = summaries[str(index)]
                if summary["entity"] != example["entity1"]:
                    raise ValueError(f"{name}: summary entity mismatch at row {index}")
                if summary["relation"] != example["relation"]:
                    raise ValueError(f"{name}: summary relation mismatch at row {index}")
                if not summary["summary"].strip():
                    raise ValueError(f"{name}: empty summary at row {index}")
        print(f"{name}: {expected} aligned examples validated")


if __name__ == "__main__":
    main()
