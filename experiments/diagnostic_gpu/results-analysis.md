# TinyRAG Diagnostic Results Analysis (23 Dec 2026)

**Hardware label (must stay in the paper):** this diagnostic rerun ran generation on a
**Colab Tesla T4 GPU** and measures **answer quality only**. It says nothing about CPU
latency or memory; those claims come only from the original CPU run and future CPU
profiling. GPU mean generation times (0.51–0.66 s/question) must never be reported as
CPU times. Sample: 500 SQuAD validation questions, 447 contexts, seed 42, 529 chunks
(1,024 characters, overlap 128), top-1 chunk to the generator, SmolLM2-1.7B-Instruct
FP32, greedy decoding, ≤32 new tokens. Model revisions pinned in `run_metadata.json`
(generator `31b70e2e…`, retriever `1110a243…`).

## Verification

Downloaded files were recomputed locally from the per-question CSVs; every headline
number matches the run summary exactly:

| Condition | n | EM (%) | Token F1 | EM-max (%) | F1-max |
|---|---:|---:|---:|---:|---:|
| MiniLM top-1 (TinyRAG) | 500 | 37.2 | 0.5179 | 44.0 | 0.5734 |
| BM25 top-1 | 500 | 39.0 | 0.5339 | 45.0 | 0.5860 |
| Gold passage | 500 | 43.8 | 0.5979 | 50.2 | 0.6502 |
| Random passage | 500 | 3.2 | 0.0878 | 3.4 | 0.1082 |
| No RAG | 500 | 5.4 | 0.1205 | 6.0 | 0.1445 |

EM/F1 are against the first gold answer (as in the original paper); EM-max/F1-max take
the best over all gold references. The GPU rerun reproduces the original CPU headline
exactly (37.2% EM, 0.5179 F1; no-RAG 5.4%, 0.1205), so quality comparisons across
conditions are on solid ground. Retrieval recomputed: MiniLM Recall@1/5/10 =
80.2/95.2/97.2%, MRR 0.870 (paper reported 0.868; trivial difference, use 0.870 for
this rerun or keep the original value labelled as the original run); BM25 =
84.2/95.6/97.4%, MRR 0.896.

Paired tests vs MiniLM top-1 (from `summary.json`): BM25 EM difference +1.8 points,
McNemar exact p = 0.175 (22 vs 13 discordant) — **not significant**; F1 difference
+0.016, bootstrap 95% CI [−0.008, +0.040] — includes zero. Gold passage +6.6 points,
p ≈ 1.0×10⁻⁸ (35 vs 2). No-RAG and random passage are far below (p < 10⁻⁴⁰).

## 1. Retrieval hit/miss split (the recall–accuracy gap, resolved)

| MiniLM retrieval | n | EM (%) | Token F1 |
|---|---:|---:|---:|
| Gold chunk at rank 1 (hit@1) | 401 | 45.1 | 0.6127 |
| Gold chunk not at rank 1 (miss@1) | 99 | 5.1 | 0.1338 |
| Gold chunk in top 5 | 476 | 38.9 | 0.5378 |
| Gold chunk outside top 5 | 24 | 4.2 | 0.1234 |

The earlier bound (EM on hits between 21.7% and 46.4%) is now exact: **45.1%**. When
the right chunk reaches the generator, the small model still fails exact match on
54.9% of questions. When retrieval misses at rank 1, EM collapses to 5.1% — the same
level as no-RAG (5.4%) — so the generator does not compensate from parametric
knowledge; it answers from whatever chunk it is given, right or wrong. Note 75 of the
99 rank-1 misses have the gold chunk at ranks 2–5, which is exactly the headroom a
top-k generator ablation (k = 3, 5) would test.

## 2. Error taxonomy (automatic pre-coding of 314 MiniLM failures)

Failures = EM 0 against the first gold answer (314 of 500). Buckets are automatic and
mutually exclusive, applied in the order retrieval → empty/refusal → numeric format →
partial overlap → wrong extraction; they are a pre-coding for hand-checking, not a
substitute for it (`failure-sample-100.csv` is the stratified hand-coding sheet).

| Bucket | Count | % of failures | Mean F1 | Reading |
|---|---:|---:|---:|---|
| Partial / verbose overlap (F1 > 0) | 110 | 35.0 | 0.469 | Right area, wrong span or extra words |
| Answer in context, wrong extraction (F1 = 0) | 83 | 26.4 | 0.000 | Gold string present in chunk, model picked something else |
| Retrieval miss at rank 1, gold in top 5 | 71 | 22.6 | 0.089 | Generator never saw the evidence |
| Numeric/date format | 27 | 8.6 | 0.486 | Right number, format differs (e.g. "1870-1939" vs "1870 to 1939") |
| Retrieval miss outside top 5 | 23 | 7.3 | 0.085 | Hard retrieval failure |
| Empty / refusal-like | 0 | 0.0 | — | Model always attempts an answer |
| Other | 0 | 0.0 | — | Every F1 = 0 hit had the gold string in context |

Examples: partial — gold "substantially increasing the atmospheric concentrations",
prediction adds "Human activities are … of greenhouse gases" (F1 0.57); wrong
extraction — gold "the University of Chicago campus", prediction "Hyde Park" (F1 0);
numeric — gold "over 600,000", prediction "600,000" (F1 0.67); retrieval miss — gold
"carbon monoxide", prediction "…displace carbon dioxide" from the wrong chunk.

Metric strictness matters: 34 of the 314 "failures" exactly match an alternate gold
reference (EM-max 44.0% vs EM 37.2%), 79 have F1 ≥ 0.5, and 159 have F1 > 0. So about
half the failures are near-misses of span/format, not ignorance. Mean prediction
length is 4.1 words vs 3.1 for gold answers — mild verbosity despite the
shortest-phrase prompt. The model never refuses (0 empty/refusal-like), which is a
deployment-relevant finding: on wrong evidence it still answers confidently
(random-passage EM 3.2%, below no-RAG 5.4%; every random-passage success was also a
no-RAG success, 0 vs 11 discordant).

## 3. Gap decomposition: retrieval vs generation

- Gold-passage ceiling: 43.8% EM. Even with perfect evidence, **56.2 points** are lost
  to generation/extraction/metric strictness. This is the dominant loss.
- Retrieval loss: 43.8 − 37.2 = **6.6 points** (35 questions gold-correct but
  MiniLM-wrong, only 2 the other way; p ≈ 10⁻⁸). Of the 99 rank-1 misses, 35 (35.4%)
  are answered correctly under the gold passage, so better retrieval/top-k could in
  principle recover up to ~7 points; the other 64 misses fail even with gold evidence.
- On rank-1 hits, MiniLM EM 45.1% vs gold-passage EM 45.9% on the same questions —
  nearly identical, confirming the retrieved chunk is not the bottleneck once it is
  the right chunk; the generator is.

**Interpretation:** the recall–accuracy gap is mostly a small-generator extraction
gap, not a retrieval gap. Improving retrieval from 80.2% to a perfect 100% Recall@1
buys at most ~6.6 EM points with this generator; the remaining ~56 points need a
better reader (extractive QA head, larger/quantized generator, constrained decoding)
or softer metrics. This directly motivates the extractive-reader baseline and the
top-k ablation, and it caps what any retriever swap can claim.

## 4. BM25 vs MiniLM, end to end

Retrieval overlap at rank 1: both hit 364, only BM25 57, only MiniLM 37, neither 42.

| Subset | n | MiniLM EM (%) | BM25 EM (%) | MiniLM F1 | BM25 F1 |
|---|---:|---:|---:|---:|---:|
| Both hit@1 | 364 | 45.9 | 45.9 | 0.617 | 0.617 |
| Only BM25 hits | 57 | 7.0 | 43.9 | 0.158 | 0.601 |
| Only MiniLM hits | 37 | 37.8 | 2.7 | 0.568 | 0.093 |
| Neither hits | 42 | 2.4 | 4.8 | 0.101 | 0.110 |

End-to-end BM25 39.0% vs MiniLM 37.2% EM is **not statistically significant**
(p = 0.175), so the paper must not claim BM25 superiority. The honest, stronger claim
is equivalence-with-different-failures: a zero-cost lexical retriever matches the
dense retriever end to end on this corpus, their errors are complementary (57 vs 37
exclusive hits; a hybrid/union retriever has clear headroom), and whichever retriever
hits, EM is ~44–46%; whichever misses, EM is ~3–7%. Retrieval choice matters through
hit/miss, not through the embedding model itself — a clean justification result for
practitioners: spend compute on the reader, or fuse retrievers cheaply, before buying
a bigger embedder. Caveat: this is a small closed corpus (447 passages) with lexical
overlap typical of SQuAD; BM25 parity may not survive corpus scaling or paraphrased
student questions — which is why the scaling experiment stays necessary.

## 5. What this means for justification and contributions

1. **Justification sharpened.** The decision question now has measured stakes:
   evidence quality swings EM between ~5% (miss) and ~45% (hit); a free lexical
   retriever is statistically tied with the dense one; and the generator ceiling
   (43.8% with gold evidence) is the binding constraint. "When is generation worth
   its cost?" can be answered with numbers instead of intuition.
2. **Contribution C2 (evidence utilisation) is now evidenced:** hit/miss split,
   gold/random controls, and the 6.6 vs 56.2 point decomposition.
3. **Contribution C1 (retrieval robustness) is partly evidenced:** BM25 parity +
   complementarity; still needs corpus scaling before any general claim.
4. **Contribution C3 (quality–cost) is not yet evidenced by this run** — GPU quality
   only. CPU peak-RSS/latency profiling and quantization remain required; do not let
   GPU timings leak into cost claims.
5. **Next experiments in priority order:** extractive reader on the same chunks
   (tests whether generation earns its cost at all), top-k = 3/5 (75 recoverable
   misses), hybrid BM25+MiniLM union (94 exclusive-hit questions), CPU profiling +
   GGUF quantization, corpus scaling to full-dev/10k.
6. **Hand-coding:** `failure-sample-100.csv` holds a stratified sample of 100 failures
   (35 partial, 26 wrong-extraction, 23 miss-top5, 9 numeric, 7 miss-outside-top5)
   with blank `human_code`/`human_notes` columns; a second coder on a subset with
   Cohen's κ is still needed before the taxonomy is reported as human-validated.

## Files

- Downloaded from Drive "TinyRag new/Calculations and Experiments": `summary.json`,
  `summary.csv`, `per_question_{minilm_top1,bm25_top1,gold_passage,random_passage,no_rag}.csv`,
  `per_question_all_conditions.csv`, `retrieval_per_question.csv`, `sample_ids.csv`,
  `run_metadata.json`.
- Produced locally (CPU): `analyse_results.py`, `failure-sample-100.csv`,
  `minilm_failures_precoded.csv` (all 314 failures with auto bucket),
  `results-analysis-2026-12-23.md` (this file).
