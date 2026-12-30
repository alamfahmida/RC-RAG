from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


def build_lexical_query(entity: str, relation: str, relation_config: dict) -> str:
    relation = relation.strip().lower()
    paraphrases = relation_config.get(relation, {}).get("paraphrases", [relation])
    return " OR ".join(f"{entity} {paraphrase}" for paraphrase in paraphrases)


def reciprocal_rank_fusion(
    dense_contexts: Iterable[dict[str, Any]],
    lexical_contexts: Iterable[dict[str, Any]],
    k_rrf: int = 0,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    if k_rrf < 0:
        raise ValueError("k_rrf must be non-negative")
    dense_contexts = list(dense_contexts)
    lexical_contexts = list(lexical_contexts)
    scores: dict[str, float] = defaultdict(float)
    passages: dict[str, dict[str, Any]] = {}
    dense_scores: dict[str, Any] = {}
    lexical_scores: dict[str, Any] = {}

    for rank, context in enumerate(dense_contexts, start=1):
        passage_id = str(context["id"])
        scores[passage_id] += 1.0 / (k_rrf + rank)
        passages[passage_id] = context
        dense_scores[passage_id] = context.get("score")
    for rank, context in enumerate(lexical_contexts, start=1):
        passage_id = str(context["id"])
        scores[passage_id] += 1.0 / (k_rrf + rank)
        passages[passage_id] = context
        lexical_scores[passage_id] = context.get("score")

    ranked_ids = sorted(scores, key=lambda passage_id: scores[passage_id], reverse=True)[:top_k]
    return [
        {
            "id": passage_id,
            "title": passages[passage_id].get("title", ""),
            "text": passages[passage_id].get("text", ""),
            "dense_score": dense_scores.get(passage_id),
            "lexical_score": lexical_scores.get(passage_id),
            "fused_score": scores[passage_id],
        }
        for passage_id in ranked_ids
    ]


class ElasticsearchRetriever:
    def __init__(self, url: str, index_name: str, request_timeout: int = 120) -> None:
        try:
            from elasticsearch import Elasticsearch
        except ImportError as exc:
            raise RuntimeError("Install the elasticsearch package to run BM25 retrieval") from exc
        self.client = Elasticsearch(url, request_timeout=request_timeout)
        self.index_name = index_name

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        body = {
            "query": {"match": {"text": {"query": query}}},
            "_source": ["title", "text"],
        }
        response = self.client.search(index=self.index_name, body=body, size=top_k)
        return [
            {
                "id": str(hit["_id"]),
                "title": hit["_source"].get("title", ""),
                "text": hit["_source"].get("text", ""),
                "score": hit.get("_score"),
            }
            for hit in response["hits"]["hits"]
        ]
