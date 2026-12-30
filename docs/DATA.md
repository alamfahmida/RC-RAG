# Data

## Included evaluation sets

| File | Examples | Description |
|---|---:|---|
| `data/malt/test.jsonl` | 1,000 | MALT-derived relation-completion evaluation split |
| `data/wikidata5m/test.jsonl` | 1,500 | Wikidata5M subset covering 12 relations and three frequency bins |

Each record contains a stable release ID, subject entity, relation, acceptable
answer aliases, natural-language question, and available frequency metadata.
Row order is fixed and aligns with the supplied retrieval and summary artifacts.

The MALT split includes the maximum subject-object co-occurrence count used in
the analysis. The Wikidata5M split includes the paper's `high-frequency`,
`mid-range`, and `long-tail` labels.

## Included artifacts

| File | Description |
|---|---|
| `artifacts/retrieval/malt_rrf_k0.jsonl.gz` | MALT dense/BM25/RRF top-20 records |
| `artifacts/retrieval/wikidata5m_rrf_k0.jsonl.gz` | Wikidata5M dense/BM25/RRF top-20 records |
| `artifacts/summaries/*_top10.json` | Cached summaries of the first 10 fused passages |
| `artifacts/summaries/*_top20.json` | Cached summaries of the first 20 fused passages |

The retrieval artifacts contain short Wikipedia passage text. Retain the
required Wikipedia/KILT attribution when redistributing them.

## Excluded resources

The repository does not contain:

- the full KILT `psgs_w100.tsv` Wikipedia passage corpus;
- Contriever passage embedding shards or FAISS indexes;
- Elasticsearch index files;
- Hugging Face model weights;
- raw caches, checkpoints, or private experiment logs.

Obtain these resources from their official distributions. The exact input
locations are supplied at runtime, never embedded in source files.

## Schema

```json
{
  "id": "wikidata5m-0001",
  "entity1_id": "Q510158",
  "entity1": "rock your baby",
  "relation_id": "P175",
  "relation": "performer",
  "entity2_id": "Q1353762",
  "entity2": "George McCrae",
  "answers": ["George McCrae"],
  "question": "Who performed rock your baby?",
  "cooccurrence_count": "20",
  "frequency_bin": "high-frequency"
}
```
