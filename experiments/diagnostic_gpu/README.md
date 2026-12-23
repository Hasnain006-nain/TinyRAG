# Diagnostic experiment (GPU, quality only)

Controlled rerun of the TinyRAG evaluation with oracle, noise and lexical
controls, run 23 Dec 2026 on a Colab **Tesla T4 GPU** for answer quality
only. It reproduces the original CPU headline exactly (MiniLM top-1 EM
37.2%, no-RAG EM 5.4%) while saving the per-question outputs the original
repository lacked.

## Conditions (n = 500 each)

| Condition | Context given to generator | EM (%) | Token F1 |
|---|---|---:|---:|
| `minilm_top1` | Top-1 MiniLM chunk | 37.2 | 0.5179 |
| `bm25_top1` | Top-1 BM25 chunk | 39.0 | 0.5339 |
| `gold_passage` | Whole gold passage (oracle) | 43.8 | 0.5979 |
| `random_passage` | Seeded non-gold passage (floor) | 3.2 | 0.0878 |
| `no_rag` | None | 5.4 | 0.1205 |

Key decomposition: on top-1 retrieval hits (n=401) EM is 45.1%; on misses
(n=99) it falls to 5.1%. Retrieval accounts for about 6.6 EM points of the
loss (gold 43.8 vs MiniLM 37.2); the remaining ~56 points are a
small-generator extraction / metric-strictness ceiling. BM25 vs MiniLM
end-to-end is not statistically significant (exact McNemar p = 0.175);
their errors are complementary. Full tables, CIs and the failure taxonomy
are in `results-analysis.md`; machine-readable results in `summary.json` /
`summary.csv`; exact environment and pinned revisions in
`run_metadata.json`.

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

- `tinyrag_diagnostic_experiments.ipynb` — Colab notebook (T4 GPU).
- `tinyrag_diagnostic_experiments.py` — the same experiment as a script
  (checkpointed per-question CSVs, resume on rerun).
- `summary.json`, `summary.csv` — condition results, hit/miss split,
  paired McNemar + bootstrap comparisons vs `minilm_top1`.
- `results-analysis.md` — paper-ready analysis and error taxonomy.
- `run_metadata.json` — hardware, versions, pinned model revisions.
