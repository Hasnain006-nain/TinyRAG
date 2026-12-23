# Experiment 2: top-k, hybrid retrieval, extractive reader (GPU, quality only)

Second diagnostic block, run 23 Dec 2026 on a Colab **Tesla T4 GPU** for
answer quality only, paired against experiment 1's `minilm_top1` baseline
(EM 37.2%, Token F1 0.5179).

## Conditions (n = 500 each)

| Condition | What changes | EM (%) | Token F1 | Mean input tokens |
|---|---|---:|---:|---:|
| `minilm_top3` | Top-3 chunks to generator | 39.2 | 0.5268 | 632 |
| `minilm_top5` | Top-5 chunks to generator | 34.6 | 0.4835 | 937 |
| `hybrid_rrf_top1` | BM25+MiniLM reciprocal-rank fusion (k=60), top-1 | 39.4 | 0.5433 | 312 |
| `extractive_reader` | Extractive span reader on top-1 MiniLM chunk | 58.2 | 0.6993 | 159 |
| `extractive_gold` | Extractive reader on gold passage | 70.4 | 0.8360 | 179 |

Hybrid retrieval reaches Recall@1 87.8% / Recall@5 97.4% (vs MiniLM
80.2% / 95.2%, BM25 84.2% / 95.6%) and is the only generative condition
significantly above the baseline (McNemar p = 0.027). More context does
not help this generator: top-3 is not significant (p = 0.268) and top-5
is worse, consistent with distraction in a longer prompt.

> **Extractive-reader caveat:** the reader
> (`deepset/minilm-uncased-squad2`, pinned revision
> `934656cdda79824eabf503ed56e15c01ddbdbe3f`) is **supervised** — fine-tuned
> on SQuAD v2 train — while the generator is zero-shot. The comparison
> shows what a cheap span extractor can do on the same evidence; it is
> not a like-for-like model comparison and must be reported with this
> asymmetry stated.

## Shared protocol

- **Sample:** 500 SQuAD validation questions, seed 42, over 447 unique source
  passages; 1,024-character chunks with 128-character overlap (529 chunks).
  The notebook/script asserts this sample and stops if it is not reproduced.
- **Retriever:** `sentence-transformers/all-MiniLM-L6-v2` (384-d), pinned
  revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- **Generator:** `HuggingFaceTB/SmolLM2-1.7B-Instruct`, FP32 (matching the
  original CPU run's dtype), pinned revision
  `31b70e2e869a7173562077fd711b654946d38674`.
- **Decoding:** greedy, `num_beams=1`, `max_new_tokens=32`, batch size 1,
  single user message through the model's chat template.
- **Prompt (RAG conditions, verbatim from the original scripts):** "Answer
  the question using only the provided context. Return ONLY the shortest
  answer phrase that directly answers the question..." followed by
  `Context:`, `Question:` and `Answer:` blocks. The no-RAG prompt is the
  same shortest-answer instruction without the context block. Full text is
  in the script (`build_rag_prompt` / `build_baseline_prompt`).

> **Hardware labelling:** generation/inference in this folder ran on a
> **Colab Tesla T4 GPU** and measures **answer quality only**. Timings are
> named `*_seconds_gpu`. They are **not** CPU latency and must never be
> quoted as CPU numbers. CPU latency/memory claims come only from the
> original laptop run (see the top-level README) and future CPU profiling.

## Files

- `tinyrag_experiment2.ipynb` — Colab notebook (T4 GPU).
- `tinyrag_experiment2.py` — the same experiment as a script.
- `summary.json`, `summary.csv` — condition results, retrieval metrics,
  hit/miss splits, paired tests vs the `minilm_top1` baseline.
- `experiment2-analysis.md` — interpretation of the five conditions.
- `run_metadata.json` — hardware, versions, pinned model revisions.
