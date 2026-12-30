# Reproducibility

## 1. Environment

```bash
conda env create -f environment.yml
conda activate rc-rag
pip install -e .
pytest
```

Use deterministic greedy decoding (`do_sample=False`) with 50 generated tokens.
Model implementations, GPU kernels, and model revisions can affect byte-level
outputs, so record the model commit and hardware for new runs.

## 2. Fast path

The release includes fused top-20 retrieval records and cached top-10/top-20
summaries. Run `scripts/generate.py` as shown in the root README. This path
does not require Elasticsearch, Contriever embeddings, the full passage corpus,
or a summarization API.

## 3. Dense retrieval rebuild

Dense retrieval follows the SELF-RAG/Contriever setup. The experiments used
`facebook/contriever-msmarco`, KILT `psgs_w100.tsv`, the corresponding Wikipedia
embedding shards, and 20 retrieved documents.

The upstream SELF-RAG checkout used during development was:

```text
https://github.com/AkariAsai/self-rag.git
revision: 1fcdc420e48f50a7d7ab1ece5494221b93252e99
```

Follow the upstream retrieval setup to download the corpus and embeddings. Use
`data/malt/test.jsonl` or `data/wikidata5m/test.jsonl` as the question file and
request 20 documents. Save one JSON object per example with a `ctxs` array; each
context must contain `id`, `title`, `text`, and `score`.

## 4. BM25 index

Start Elasticsearch 8.x, then index the KILT passage file:

```bash
python scripts/index_corpus.py \
  --passages /path/to/psgs_w100.tsv \
  --url http://localhost:9201 \
  --index psgs_index \
  --checkpoint indexes/indexed_ids.txt
```

Index construction is resumable through the checkpoint file.

## 5. Paraphrase-guided retrieval and RRF

MALT:

```bash
python scripts/retrieve.py \
  --dataset data/malt/test.jsonl \
  --dense-results /path/to/malt_dense_top20.jsonl \
  --relations configs/relations_malt.json \
  --es-url http://localhost:9201 \
  --es-index psgs_index \
  --top-k 20 \
  --k-rrf 0 \
  --output outputs/malt_rrf_k0.jsonl.gz
```

Use `data/wikidata5m/test.jsonl` and
`configs/relations_wikidata5m.json` for Wikidata5M.

For a passage at rank `r`, each retriever contributes `1 / (k + r)` to its RRF
score. Dense and BM25 contributions are summed by passage ID and the top 20 are
retained.

## 6. Context summarization

The exact caches used for the released experiments are included. To regenerate
them, set `OPENAI_API_KEY` in the environment and run:

```bash
python scripts/summarize.py \
  --retrieval outputs/malt_rrf_k0.jsonl.gz \
  --relations configs/relations_malt.json \
  --top-k 10 \
  --model gpt-4o-mini \
  --output outputs/malt_top10_summaries.json
```

The script resumes from an existing output cache. Never put a key in source
code, shell history, configuration files, or committed environment files.

## 7. Relation completion and evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate.py \
  --dataset data/malt/test.jsonl \
  --summaries outputs/malt_top10_summaries.json \
  --relations configs/relations_malt.json \
  --model meta-llama/Llama-2-7b-chat-hf \
  --output-dir outputs/malt_top10
```

The script validates dataset-summary alignment before generation and reports
phrase-level exact match plus Jaccard approximate match at threshold 0.6.

## 8. Integrity checks

Run the public-release audit before every push:

```bash
python scripts/check_public_release.py
```

Checksums for release data and artifacts are stored in `MANIFEST.sha256`.
Verify them with:

```bash
sha256sum -c MANIFEST.sha256
```
