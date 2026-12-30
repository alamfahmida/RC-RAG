#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from rc_rag.io import load_relation_config
from rc_rag.summarization import generate_summary_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate relation-guided context summaries")
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--relations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, choices=[10, 20], required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_summary_cache(
        retrieval_path=args.retrieval,
        output_path=args.output,
        relation_config=load_relation_config(args.relations),
        top_k=args.top_k,
        model=args.model,
    )


if __name__ == "__main__":
    main()
