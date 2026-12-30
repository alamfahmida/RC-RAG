from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rc_rag.evaluation import aggregate_by_frequency, aggregate_scores, score_prediction
from rc_rag.io import iter_jsonl, read_json


def build_generation_prompt(
    entity: str,
    relation: str,
    summary: str,
    relation_config: dict[str, dict[str, Any]],
    include_paraphrases: bool = True,
) -> str:
    question = relation_config[relation]["question"].format(entity=entity)
    guidance = ""
    if include_paraphrases:
        paraphrases = ", ".join(relation_config[relation]["paraphrases"])
        guidance = (
            "Pay special attention to sentences containing any of the following "
            f"relation-specific keywords in the summary:\n{paraphrases}\n\n"
        )
    return (
        "### Instruction:\n"
        "Given the following summary, answer the question based on the entity and relation.\n"
        f"{guidance}"
        f"### Entity:\n{entity}\n\n"
        f"### Relation:\n{relation}\n\n"
        f"### Summary:\n{summary}\n\n"
        f"### Question:\n{question}\n\n"
        "### Answer:"
    )


def clean_generation(text: str) -> str:
    answer = text.split("Answer:")[-1].strip()
    return answer.splitlines()[0].strip() if answer else ""


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_model(model_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = device
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if resolved_device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(resolved_device)
    model.eval()
    return tokenizer, model, resolved_device


def run_generation(
    dataset_path: str | Path,
    summary_path: str | Path,
    relation_config: dict[str, dict[str, Any]],
    model_name: str,
    output_dir: str | Path,
    include_paraphrases: bool = True,
    device: str = "auto",
    max_input_tokens: int = 2048,
    max_new_tokens: int = 50,
) -> dict[str, float | int]:
    import torch
    from tqdm import tqdm

    dataset = list(iter_jsonl(dataset_path))
    summaries = read_json(summary_path)
    if len(dataset) != len(summaries):
        raise ValueError(f"Dataset has {len(dataset)} rows but summary cache has {len(summaries)}")

    tokenizer, model, resolved_device = _load_model(model_name, device)
    rows = []
    for index, example in enumerate(tqdm(dataset, desc=f"Generating with {model_name}")):
        summary_record = summaries[str(index)]
        entity = str(example["entity1"])
        relation = str(example["relation"]).strip().lower()
        if summary_record["entity"] != entity or summary_record["relation"] != relation:
            raise ValueError(f"Summary alignment mismatch at row {index}")
        summary = str(summary_record["summary"])
        prompt = build_generation_prompt(
            entity,
            relation,
            summary,
            relation_config,
            include_paraphrases=include_paraphrases,
        )
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        inputs.pop("token_type_ids", None)
        inputs = {key: value.to(resolved_device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        raw_generation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        prediction = clean_generation(raw_generation)
        scores = score_prediction(prediction, example["answers"])
        rows.append(
            {
                "id": example["id"],
                "entity1": entity,
                "relation": relation,
                "frequency_bin": example.get("frequency_bin", ""),
                "summary_context": summary,
                "processed_prediction": prediction,
                "raw_generation": raw_generation,
                "gold_answers_json": json.dumps(example["answers"], ensure_ascii=False),
                **scores,
            }
        )

    output_dir = Path(output_dir)
    _write_csv(output_dir / "predictions.csv", rows)
    overall = aggregate_scores(rows)
    frequency_rows = aggregate_by_frequency(rows)
    _write_csv(output_dir / "frequency_summary.csv", frequency_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "model": model_name,
                "include_paraphrases": include_paraphrases,
                **overall,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return overall
