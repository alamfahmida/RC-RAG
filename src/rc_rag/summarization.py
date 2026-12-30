from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from rc_rag.io import iter_jsonl, read_json, write_json


def build_summary_prompt(
    entity: str,
    relation: str,
    contexts: list[str],
    relation_config: dict[str, dict[str, Any]],
) -> str:
    metadata = relation_config[relation]
    entity_types = ", ".join(metadata["expected_types"])
    paraphrases = ", ".join(metadata["paraphrases"])
    context_text = " ".join(contexts)
    return (
        "Summarize the following context to best represent the relation between:\n"
        f"Entity1: {entity}\n"
        f"Relation: {relation}\n\n"
        f"Focus on sentences that have Entity2 of type {entity_types} that goes with "
        "Entity1 and the relation. "
        "Give higher importance to sentences containing relation-specific keywords: "
        f"{paraphrases}. Keep it concise (about 80-120 words) while maintaining "
        f"relational accuracy.\n\nContext:\n{context_text}"
    )


def summarize_openai(prompt: str, model: str, retries: int = 3) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required only when regenerating summaries")
    from openai import OpenAI

    client = OpenAI()
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Summary generation failed")


def generate_summary_cache(
    retrieval_path: str | Path,
    output_path: str | Path,
    relation_config: dict[str, dict[str, Any]],
    top_k: int,
    model: str = "gpt-4o-mini",
    checkpoint_every: int = 20,
) -> dict[str, dict[str, str]]:
    output_path = Path(output_path)
    summaries = read_json(output_path) if output_path.exists() else {}
    for index, record in enumerate(iter_jsonl(retrieval_path)):
        key = str(index)
        if key in summaries:
            continue
        entity = str(record["entity"])
        relation = str(record["relation"]).strip().lower()
        contexts = [str(item["text"]) for item in record.get("fused_ctxs", [])[:top_k]]
        prompt = build_summary_prompt(entity, relation, contexts, relation_config)
        summaries[key] = {
            "entity": entity,
            "relation": relation,
            "summary": summarize_openai(prompt, model=model),
        }
        if index % checkpoint_every == 0:
            write_json(output_path, summaries)
    write_json(output_path, summaries)
    return summaries
