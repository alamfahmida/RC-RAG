from rc_rag.evaluation import best_subsequence_jaccard, phrase_exact_match, score_prediction


def test_phrase_exact_match_accepts_alias_in_sentence() -> None:
    assert phrase_exact_match("The answer is Barnard College.", ["Barnard College"])


def test_phrase_exact_match_rejects_partial_word() -> None:
    assert not phrase_exact_match("Yorkshire", ["York"])


def test_subsequence_jaccard_matches_multiword_answer() -> None:
    assert best_subsequence_jaccard("It was New York City", ["New York City"]) == 1.0


def test_score_prediction_uses_point_six_threshold() -> None:
    result = score_prediction("New York", ["New York City"])
    assert result["jaccard_similarity"] == 2 / 3
    assert result["jaccard_match"] == 1
