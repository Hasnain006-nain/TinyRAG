# TinyRAG experiment 3 — Lane 1 (SciQ) + Lane 2 (second generator)

## Hardware: GPU (Colab T4), not CPU
All inference runs on the Colab **T4 GPU**. Every timing column is named
`inference_seconds_gpu` and is GPU time. These results are **answer-quality
evidence only** — never report them as CPU latency or CPU memory.

## Why
Strict-reviewer flaws F1/F2: on SQuAD the extractive reader
(deepset/minilm-uncased-squad2, fine-tuned on SQuAD v2 train, EM 58.2%)
vs zero-shot SmolLM2 (EM 37.2%) contest is trained-on-the-benchmark, and
all end-to-end evidence is one 500-question SQuAD sample, one generator.
Lane 1 repeats the contest on a second dataset where the reader was not
trained; Lane 2 checks whether the generator conclusion survives a
different small generator.

## Lane 1 — SciQ (second dataset, fair reader)
- Dataset `allenai/sciq`, **validation** split (1,000 rows; fields
  `question`, `correct_answer`, `distractor1–3`, `support` — schema and
  split sizes verified on the HF dataset page, 23 Dec 2026).
- Rows with empty `support`/`question`/`correct_answer` are filtered
  **before** sampling (SciQ support can be empty), then 500 rows sampled
  with pandas `sample(n=500, random_state=42)` on the filtered frame in
  original validation order. `question_id = sciq_val_<original row index>`.
- Corpus: sampled supports, exact duplicates de-duplicated (as SQuAD
  contexts were), chunked **1024 chars / 128 overlap** (identical to
  experiments 1–2). Retrieval gold = any chunk of the question's own
  support document (SciQ answers are not guaranteed verbatim spans;
  `gold_answer_in_support` verbatim flag is recorded and split in summary).
- Retrieval over all 500: MiniLM top-1, BM25 top-1, hybrid RRF (k=60)
  top-1 → Recall@1/3/5/10, MRR, paired hit@1 McNemar (Holm within the
  retrieval family), bootstrap MRR/Recall@1 differences.
- End-to-end (500 each): `sciq_smollm_minilm_top1`,
  `sciq_extractive_minilm_top1` (same reader, same MiniLM top-1 chunk;
  reader fine-tuned on SQuAD v2, **not SciQ** — backbone pretraining
  exposure to SciQ text cannot be ruled out, state that caveat),
  `sciq_smollm_gold_support` (whole gold support), `sciq_smollm_no_rag`.
- Optional flag `--include-sciq-bm25-hybrid-generative` adds
  `sciq_smollm_bm25_top1` + `sciq_smollm_hybrid_rrf_top1` (+1,000
  generations) for end-to-end retriever comparison on SciQ. Off by default.

## Lane 2 — second generator on original SQuAD sample
- `Qwen/Qwen2.5-1.5B-Instruct` (1.5B, **ungated**, Apache-2.0 — verified
  via HF search 23 Dec 2026; similar size class to SmolLM2-1.7B; Llama-3.2
  instruct repos are gated, so not used).
- Exact seed-42 SQuAD sample (asserted 500/447/529), same MiniLM retrieval,
  same prompt text, greedy, ≤32 new tokens, FP32. Each generator uses its
  native chat template (recorded in metadata).
- Conditions (500 each): `squad_qwen_minilm_top1`,
  `squad_qwen_gold_passage`.
- Paired vs experiment-1 SmolLM2 CSVs (`per_question_minilm_top1.csv`,
  `per_question_gold_passage.csv`) searched in the output dir then its
  parent — both already exist in Drive `Calculations and Experiments/`,
  so with the notebook's output subfolder they are found automatically.
  If absent, summary records `baseline_csv_not_found`; nothing invented.

## Statistics
EM + Wilson 95% CI; F1 + bootstrap 95% CI (10,000 resamples, seed 42);
exact McNemar with discordant counts for pre-specified primary contrasts
(SciQ extractive-vs-SmolLM, gold-vs-top1, top1-vs-no-RAG; Qwen gold-vs-top1,
Qwen-vs-SmolLM top1 and gold) with **Holm-adjusted p** across that family;
paired bootstrap EM/F1 differences. Hit/miss and verbatim-answer splits.

## Checkpointing / revisions
One CSV per condition, appended+flushed per question; re-running resumes
and skips finished ids; inference-error rows are dropped and retried on
resume. HF revisions for the dataset and every model are resolved, pinned
for the run and recorded in `run_metadata.json`; a resume resolving
different revisions stops (fresh output dir or `--allow-revision-change`).

## Outputs
Drive `TinyRag new/Calculations and Experiments/experiment3_lane1_lane2/`
if Drive mounts, else `/content/tinyrag_experiment3_lane1_lane2_outputs`.
Per-condition `per_question_<condition>.csv`, `per_question_all_conditions.csv`,
`summary.csv/json`, `retrieval_metrics.json`,
`sciq/squad_retrieval_per_question.csv`, `sciq/squad_sample_ids.csv`,
`run_metadata.json`, `dev-v1.1.json` (downloaded SQuAD cache).

## Estimated runtime (estimate, not measured)
Default: **2,500 generations** (SciQ SmolLM2 3×500 + SQuAD Qwen 2×500)
+ **500 extractive** inferences. SciQ supports are short (top-1 prompt
roughly ~150–300 tokens); SQuAD Qwen prompts ~300 tokens; ≤32 output
tokens, FP32 ~1.5–1.7B on T4, batch 1. At assumed ~0.3–0.9 s/question
generation is roughly **15–40 minutes**; extractive <2 minutes; plus
downloads (SmolLM2 ~3.4 GB, Qwen ~3.1 GB, MiniLM ~90 MB, reader ~130 MB,
SciQ small) and pip installs: plan **25–55 minutes** wall-clock.
Optional BM25/hybrid generative adds 1,000 generations (~5–15 min more).
Basis: token counts/model sizes and experiment-2 rate assumptions;
per-question rates are assumptions until the progress log (every 25
questions, with ETA) replaces them. Checkpointing means a disconnect
costs at most the in-flight question.

## How outputs map to the paper
- Second-dataset table: SciQ retrieval (MiniLM/BM25/hybrid) + EM/F1 for
  SmolLM2 top-1 / extractive top-1 / gold / no-RAG, with the
  not-trained-on-SciQ fairness statement and verbatim-answer split.
- Reader-choice claim: SciQ extractive-vs-generative paired test is the
  fair arm F1 demands; SQuAD 58.2 vs 37.2 stays labelled supervised.
- Generator robustness: Qwen vs SmolLM2 paired EM/F1 on identical SQuAD
  evidence (top-1 and gold).
- NOT for: latency/memory tables (GPU timings), CPU claims of any kind.

## Validation done before delivery (23 Dec 2026, Muse's PC, CPU)
- `py_compile` clean; `--self-test` passed: EM/F1, Wilson vs audit values,
  exact McNemar vs audit p≈3.4e-43, Holm hand-checked, bootstrap, RRF,
  span selection, prompts, synthetic SciQ (empty-support filter, seed-42
  sampling determinism, duplicate-support dedup, chunking ≤1024, BM25,
  contexts), checkpoint resume + inference-error retry, summary builder.
- Retrieval-only local run (`--retrieval-only --skip-minilm`, official
  dev-v1.1.json + **synthetic** SciQ JSONL, test data only): SQuAD sample
  reproduced exactly (500/447/529); SQuAD BM25 Recall@1 84.2%, @3 94.0%,
  @5 95.6%, @10 97.4%, MRR 0.896 — identical to the audit.
- Summary/external-baseline pairing exercised on synthetic relabelled CSVs
  in /tmp (identical-copy test: diff 0, p=1 as expected; not a result).
- Notebook JSON valid (nbformat 4, T4 GPU metadata); embedded
  `%%writefile` script byte-identical to the `.py` and compiles.
- Real SciQ download, MiniLM encoding and all generation/reader inference
  **not** run locally (no torch/datasets on this VM). First real run is
  Colab T4. Smoke option there: `--limit 5` (checkpoints kept, full run
  resumes) before the full run.
