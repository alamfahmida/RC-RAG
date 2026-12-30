# Baselines

Baseline implementations are not copied into this repository. Clone each
upstream project into a separate directory and use its own pinned environment.
This avoids dependency conflicts between the main pipeline, RECOMP, and
SELF-RAG.

## SELF-RAG

```text
Repository: https://github.com/AkariAsai/self-rag.git
Revision:   1fcdc420e48f50a7d7ab1ece5494221b93252e99
Model:      selfrag/selfrag_llama2_7b
Mode:       adaptive_retrieval
Threshold:  0.2
Documents:  10 or 20
```

Use the benchmark `question` and `answers` fields as SELF-RAG input. Preserve
the released row order when joining predictions back to benchmark metadata.

## RECOMP

```text
Repository: https://github.com/carriex/recomp.git
Revision:   a84486fd2ce6aa2fd7133f9c6dcfecb0dc8df548
Compressor: fangyuan/nq_abstractive_compressor
```

The historical RECOMP setup uses Transformers 4.28.1 and should remain in a
separate Python environment. Generate compressed contexts first, then run the
same relation-completion evaluator used for the main pipeline.

## Vanilla RAG

Use the dense retrieval output directly, concatenate the first 10 or 20
passages, and run the same generator and evaluation metrics. Do not apply BM25,
RRF, or context summarization.

## Reporting

Always report the retrieval depth, model revision, decoding parameters,
environment, and whether cached or regenerated summaries were used.
