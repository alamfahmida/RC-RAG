#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from rc_rag.generation import run_generation
from rc_rag.io import load_relation_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and evaluate RC-RAG predictions")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--summaries", type=Path, required=True)
    parser.add_argument("--relations", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--without-paraphrases", action="store_true")
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_generation(
        dataset_path=args.dataset,
        summary_path=args.summaries,
        relation_config=load_relation_config(args.relations),
        model_name=args.model,
        output_dir=args.output_dir,
        include_paraphrases=not args.without_paraphrases,
        device=args.device,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    print(
        f"EM: {summary['exact_match_pct']:.2f}% | "
        f"AM: {summary['jaccard_match_pct']:.2f}% | "
        f"N: {summary['total_examples']}"
    )


if __name__ == "__main__":
    main()
