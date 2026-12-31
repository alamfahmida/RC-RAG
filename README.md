# RC-RAG

[Paper: *Bridging the Long-Tail Gap: Robust Retrieval-Augmented Relation Completion via Multi-Stage Paraphrase Infusion*](https://aclanthology.org/2026.findings-aacl.143/)

> RC-RAG is a training-free retrieval-augmented framework for relation completion in long-tail knowledge bases. It strengthens the entire reasoning pipeline by injecting relation paraphrases into three stages—hybrid retrieval, context summarization, and final answer generation—without requiring additional model training or fine-tuning. This repository provides the implementation, benchmark configurations, data, and reproduction scripts needed to apply RC-RAG to sparse and difficult relation queries.

![RC-RAG pipeline](figures/rc_rag_pipeline.svg)

## Repository contents

```text
artifacts/             Precomputed RRF retrieval and summary caches
configs/               Dataset-specific relation paraphrases and templates
data/                  Evaluation examples and gold answers
docs/                  Data, baseline, and full reproduction instructions
figures/               Vector pipeline figure
scripts/               Indexing, retrieval, summarization, generation, evaluation
src/rc_rag/            Reusable implementation
tests/                  Metric and RRF unit tests
```

Large Wikipedia corpora, passage embeddings, search indexes, checkpoints, and
model weights are intentionally excluded. See [Data](docs/DATA.md) for their
provenance and [Reproducibility](docs/REPRODUCIBILITY.md) for the full pipeline.

## Installation

```bash
conda env create -f environment.yml
conda activate rc-rag
pip install -e .
pytest
```

The pinned environment uses Python 3.10, PyTorch 2.4.1 with CUDA 12.1, and
Transformers 5.13.1. A CUDA-compatible PyTorch build may be substituted when
the host CUDA version differs.

## API-free reproduction

The provided summary caches allow generation and evaluation without making any
OpenAI API request. Llama 2 is gated on Hugging Face; request access to the
model and authenticate with your own Hugging Face account before running it.

### MALT

Top-10:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --dataset data/malt/test.jsonl \
  --summaries artifacts/summaries/malt_top10.json \
  --relations configs/relations_malt.json \
  --model meta-llama/Llama-2-7b-chat-hf \
  --output-dir outputs/malt_top10
```

Top-20 uses the same command with
`artifacts/summaries/malt_top20.json` and a different output directory.

### Wikidata5M

Top-10:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --dataset data/wikidata5m/test.jsonl \
  --summaries artifacts/summaries/wikidata5m_top10.json \
  --relations configs/relations_wikidata5m.json \
  --model meta-llama/Llama-2-7b-chat-hf \
  --output-dir outputs/wikidata5m_top10
```

Top-20 uses `artifacts/summaries/wikidata5m_top20.json`.

Each run writes:

- `predictions.csv`: generated answers and per-example scores;
- `summary.json`: overall exact and approximate match;
- `frequency_summary.csv`: frequency-bin results when bin labels are available.

## Rebuilding summaries

Regenerating summaries is optional. It requires an API key supplied through the
environment; keys are never read from source files or command-line arguments.

```bash
export OPENAI_API_KEY="your-key"
python scripts/summarize.py \
  --retrieval artifacts/retrieval/wikidata5m_rrf_k0.jsonl.gz \
  --relations configs/relations_wikidata5m.json \
  --top-k 10 \
  --model gpt-4o-mini \
  --output outputs/wikidata5m_top10_summaries.json
```

Do not commit `.env` files or credentials. The included `.gitignore` excludes
common credential and output locations.

## Full retrieval pipeline

The included fused artifacts are the fastest route to generation experiments.
To rebuild retrieval from the KILT Wikipedia passages and Contriever
embeddings, follow [Reproducibility](docs/REPRODUCIBILITY.md). The retrieval
configuration is BM25 plus `facebook/contriever-msmarco`, fused with reciprocal
rank fusion using `k=0`, retaining 20 passages.

## Evaluation

Exact match is phrase-level matching after lowercasing and punctuation removal.
Approximate match is the best token-set Jaccard similarity over all contiguous
prediction subsequences, with threshold `0.6`.

```bash
python scripts/evaluate.py --predictions outputs/wikidata5m_top10/predictions.csv
```

Reference scores are provided in
[`results/reference/rc_rag_scores.csv`](results/reference/rc_rag_scores.csv).

## Resource guide

| Operation | Main requirement |
|---|---|
| Evaluate existing predictions | CPU only |
| Generate with a 7B model in FP16 | One GPU with approximately 16 GB VRAM |
| Build Elasticsearch BM25 index | Local Elasticsearch and substantial disk space |
| Build full Contriever index | High-memory host, GPU, passage corpus, embedding shards |
| Use cached summaries | No summarization API calls |

The full Wikipedia retrieval rebuild is the expensive stage. The compressed
retrieval and summary artifacts are included so most experiments can skip it.

## Baselines

RECOMP and SELF-RAG require separate legacy environments. Their upstream
revisions and commands are documented in [Baselines](docs/BASELINES.md); their
source trees and model checkpoints are not vendored here.

## Citation

Please cite the paper.
Paper: [ACL Anthology](https://aclanthology.org/2026.findings-aacl.143/)  
```bibtex
@inproceedings{alam-etal-2026-bridging,
  title = "Bridging the Long-Tail Gap: Robust Retrieval-Augmented Relation Completion via Multi-Stage Paraphrase Infusion",
  author = "Alam, Fahmida and Surdeanu, Mihai and Riloff, Ellen",
  booktitle = "Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026",
  month = nov,
  year = "2026",
  address = "Hengqin, China",
  publisher = "Association for Computational Linguistics",
  pages = "2805--2823",
  doi = "10.18653/2026.findings-aacl.143",
  url = "https://aclanthology.org/2026.findings-aacl.143/"
}
