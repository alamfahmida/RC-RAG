#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from elasticsearch import Elasticsearch, helpers
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index KILT Wikipedia passages in Elasticsearch")
    parser.add_argument("--passages", type=Path, required=True, help="Path to psgs_w100.tsv")
    parser.add_argument("--url", default="http://localhost:9201")
    parser.add_argument("--index", default="psgs_index")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--checkpoint", type=Path, default=Path("indexes/indexed_ids.txt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = Elasticsearch(args.url, request_timeout=120)
    if not client.indices.exists(index=args.index):
        client.indices.create(
            index=args.index,
            mappings={
                "properties": {
                    "title": {"type": "text"},
                    "text": {"type": "text"},
                }
            },
        )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.checkpoint.exists():
        completed = set(args.checkpoint.read_text(encoding="utf-8").splitlines())

    def actions():
        with args.passages.open(encoding="utf-8", newline="") as handle:
            for row in tqdm(csv.DictReader(handle, delimiter="\t"), desc="Indexing passages"):
                passage_id = str(row["id"])
                if passage_id in completed:
                    continue
                yield {
                    "_index": args.index,
                    "_id": passage_id,
                    "_source": {"title": row["title"], "text": row["text"]},
                }

    buffer: list[dict] = []
    for action in actions():
        buffer.append(action)
        if len(buffer) < args.batch_size:
            continue
        helpers.bulk(client, buffer, request_timeout=120)
        with args.checkpoint.open("a", encoding="utf-8") as handle:
            handle.writelines(f"{item['_id']}\n" for item in buffer)
        buffer.clear()
    if buffer:
        helpers.bulk(client, buffer, request_timeout=120)
        with args.checkpoint.open("a", encoding="utf-8") as handle:
            handle.writelines(f"{item['_id']}\n" for item in buffer)


if __name__ == "__main__":
    main()
