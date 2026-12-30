#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rc_rag.io import iter_jsonl, load_relation_config, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert benchmark metadata to RC-RAG JSONL")
    parser.add_argument("--name", choices=["malt", "wikidata5m"], required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True, help="JSONL with question and answers")
    parser.add_argument("--relations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cooccurrence-metadata", type=Path)
    parser.add_argument(
        "--alignment",
        type=Path,
        help="Optional retrieval JSONL whose entity and relation labels define release order",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    metadata = read_csv(args.metadata)
    gold = list(iter_jsonl(args.gold))
    if len(metadata) != len(gold):
        raise ValueError(f"Metadata has {len(metadata)} rows but gold file has {len(gold)}")
    counts = read_csv(args.cooccurrence_metadata) if args.cooccurrence_metadata else None
    if counts is not None and len(counts) != len(metadata):
        raise ValueError("Co-occurrence metadata is not aligned with the benchmark")
    alignment = list(iter_jsonl(args.alignment)) if args.alignment else None
    if alignment is not None and len(alignment) != len(metadata):
        raise ValueError("Alignment file is not aligned with the benchmark")
    relation_config = load_relation_config(args.relations)
    rows = []
    for index, (meta, gold_row) in enumerate(zip(metadata, gold, strict=True), start=1):
        aligned_row = alignment[index - 1] if alignment else meta
        entity = str(aligned_row.get("entity") or aligned_row["entity1"]).strip()
        relation = str(aligned_row.get("relation", meta["relation"])).strip().lower()
        question = gold_row.get("question") or relation_config[relation]["question"].format(
            entity=entity
        )
        answers = []
        for answer in gold_row["answers"]:
            answers.extend(part.strip() for part in str(answer).split(";") if part.strip())
        count_row = counts[index - 1] if counts else meta
        rows.append(
            {
                "id": f"{args.name}-{index:04d}",
                "entity1_id": meta.get("entity1_id", ""),
                "entity1": entity,
                "entity1_type": meta.get("entity1_type", ""),
                "relation_id": meta.get("relation_id", ""),
                "relation": relation,
                "entity2_id": meta.get("entity2_id", meta.get("entity2_ids", "")),
                "entity2": meta.get("entity2", ""),
                "answers": answers,
                "question": question,
                "cooccurrence_count": count_row.get(
                    "cooccurrence_count", count_row.get("cooccurrence_max", "")
                ),
                "frequency_bin": meta.get("frequency_bin", ""),
            }
        )
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
