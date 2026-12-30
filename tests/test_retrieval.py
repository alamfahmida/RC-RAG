from rc_rag.retrieval import build_lexical_query, reciprocal_rank_fusion


def test_lexical_query_expands_relation() -> None:
    config = {"educated at": {"paraphrases": ["studied at", "alma mater"]}}
    assert build_lexical_query("Alice", "educated at", config) == (
        "Alice studied at OR Alice alma mater"
    )


def test_rrf_rewards_overlap() -> None:
    dense = [{"id": "a", "text": "A", "score": 2.0}, {"id": "b", "text": "B", "score": 1.0}]
    lexical = [
        {"id": "b", "text": "B", "score": 4.0},
        {"id": "c", "text": "C", "score": 3.0},
    ]
    fused = reciprocal_rank_fusion(dense, lexical, k_rrf=0, top_k=3)
    assert fused[0]["id"] == "b"
    assert fused[0]["fused_score"] == 1.5
