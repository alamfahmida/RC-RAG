#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from rc_rag.io import iter_jsonl, load_relation_config, write_jsonl
from rc_rag.retrieval import ElasticsearchRetriever, build_lexical_query, reciprocal_rank_fusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paraphrase-guided BM25 and RRF fusion")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dense-results", type=Path, required=True)
    parser.add_argument("--relations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexical-output", type=Path)
    parser.add_argument("--es-url", default="http://localhost:9201")
    parser.add_argument("--es-index", default="psgs_index")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--k-rrf", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = list(iter_jsonl(args.dataset))
    dense_rows = list(iter_jsonl(args.dense_results))
    if len(examples) != len(dense_rows):
        raise ValueError(
            f"Dataset has {len(examples)} rows but dense retrieval has {len(dense_rows)}"
        )
    relation_config = load_relation_config(args.relations)
    retriever = ElasticsearchRetriever(args.es_url, args.es_index)
    fused_rows = []
    lexical_rows = []
    for example, dense_row in tqdm(
        zip(examples, dense_rows, strict=True),
        total=len(examples),
        desc="Hybrid retrieval",
    ):
        entity = str(example["entity1"])
        relation = str(example["relation"]).strip().lower()
        query = build_lexical_query(entity, relation, relation_config)
        lexical_contexts = retriever.search(query, args.top_k)
        dense_contexts = dense_row.get("ctxs", dense_row.get("dense_ctxs", []))[: args.top_k]
        fused_contexts = reciprocal_rank_fusion(
            dense_contexts,
            lexical_contexts,
            k_rrf=args.k_rrf,
            top_k=args.top_k,
        )
        lexical_rows.append(
            {
                "id": example["id"],
                "entity": entity,
                "relation": relation,
                "query": query,
                "lexical_ctxs": lexical_contexts,
            }
        )
        fused_rows.append(
            {
                "id": example["id"],
                "entity": entity,
                "relation": relation,
                "query": query,
                "dense_ctxs": dense_contexts,
                "lexical_ctxs": lexical_contexts,
                "fused_ctxs": fused_contexts,
            }
        )
    write_jsonl(args.output, fused_rows)
    if args.lexical_output:
        write_jsonl(args.lexical_output, lexical_rows)


if __name__ == "__main__":
    main()
