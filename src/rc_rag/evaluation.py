from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable


JACCARD_THRESHOLD = 0.6


def clean_text(text: str) -> str:
    return re.sub(r"[^\w\s]", "", str(text).lower().strip())


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


def phrase_exact_match(prediction: str, answers: Iterable[str]) -> bool:
    prediction_clean = clean_text(prediction)
    for answer in answers:
        answer_clean = clean_text(answer)
        if not answer_clean:
            continue
        pattern = r"\b" + re.escape(answer_clean).replace(r"\ ", r"\s+") + r"\b"
        if re.search(pattern, prediction_clean):
            return True
    return False


def best_subsequence_jaccard(prediction: str, answers: Iterable[str]) -> float:
    prediction_tokens = tokenize(prediction)
    best = 0.0
    for answer in answers:
        answer_tokens = set(tokenize(answer))
        if not answer_tokens:
            continue
        for start in range(len(prediction_tokens)):
            for stop in range(start + 1, len(prediction_tokens) + 1):
                candidate = set(prediction_tokens[start:stop])
                union = answer_tokens | candidate
                score = len(answer_tokens & candidate) / len(union) if union else 0.0
                best = max(best, score)
    return best


def score_prediction(
    prediction: str,
    answers: Iterable[str],
    threshold: float = JACCARD_THRESHOLD,
) -> dict[str, float | int]:
    answer_list = list(answers)
    exact = phrase_exact_match(prediction, answer_list)
    jaccard = best_subsequence_jaccard(prediction, answer_list)
    return {
        "exact_match": int(exact),
        "jaccard_similarity": jaccard,
        "jaccard_match": int(jaccard >= threshold),
    }


def aggregate_scores(rows: Iterable[dict]) -> dict[str, float | int]:
    rows = list(rows)
    total = len(rows)
    exact_count = sum(int(row["exact_match"]) for row in rows)
    jaccard_count = sum(int(row["jaccard_match"]) for row in rows)
    return {
        "total_examples": total,
        "exact_match_count": exact_count,
        "exact_match_pct": 100.0 * exact_count / total if total else 0.0,
        "jaccard_match_count": jaccard_count,
        "jaccard_match_pct": 100.0 * jaccard_count / total if total else 0.0,
    }


def aggregate_by_frequency(rows: Iterable[dict]) -> list[dict[str, float | int | str]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("frequency_bin", ""))].append(row)
    order = {"high-frequency": 0, "mid-range": 1, "long-tail": 2, "": 3}
    result = []
    for name in sorted(grouped, key=lambda value: (order.get(value, 99), value)):
        result.append({"frequency_bin": name, **aggregate_scores(grouped[name])})
    return result
