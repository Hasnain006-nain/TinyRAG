# TinyRAG

**When is generation worth its cost? A component study of retrieval-augmented
question answering for a CPU-only laptop.**

TinyRAG is a small offline RAG system — `all-MiniLM-L6-v2` dense retrieval
(with BM25 and reciprocal-rank-fusion hybrid variants) plus a small reader —
studied through controlled component comparisons rather than one system
score. The full manuscript is in [`paper/paper-final.md`](paper/paper-final.md).

The central finding, bounded to extractive-style factual questions in the
settings tested: retrieval is cheap and effective, while small-model
generation is the stage whose measured cost is hardest to justify against a
lightweight extractive reader. That conclusion is qualified throughout —
see *Limitations* below and Sections 7–8 of the paper.

## Hardware labels (read this first)

Every result in this repository is labelled by the hardware it was measured
on. Quality results from a GPU are never reported as CPU latency or memory.

| Label | Hardware | Used for |
|---|---|---|
| **i7 laptop** | Intel i7-10610U laptop, 16 GB RAM class (original TinyRAG machine) | Original end-to-end CPU run; extractive-reader profiling (n=50) |
| **VM CPU** | Shared VM, AMD EPYC vCPUs (4 threads used), 7.8 GB RAM | Stage-wise CPU profiling, 4-bit quantised generation, course-material pilot readers, corpus scaling |
| **GPU (Colab T4)** | NVIDIA Tesla T4 | Diagnostic, experiment 2 and experiment 3 answer-quality comparisons only — **not** CPU latency/memory evidence |

## Key results

All numbers below are taken from `paper/paper-final.md` and the result files
in `experiments/`.

### SQuAD, original system and diagnostics (500 validation questions, closed corpus of 447 passages / 529 chunks)

| Condition | Hardware | Exact Match | Notes |
|---|---|---:|---|
| No retrieval (SmolLM2-1.7B-Instruct) | i7 laptop / GPU diagnostic | 5.4% | Baseline |
| MiniLM top-1 → SmolLM2 generation | i7 laptop (original run) | **37.2%** | Recall@1 80.2%; mean generation 10.98 s/question |
| BM25 top-1 → SmolLM2 | GPU, quality only | 39.0% | No detected difference from dense (not significant; not proven equivalent) |
| Hybrid (RRF) top-1 → SmolLM2 | GPU, quality only | 39.4% | +2.2 points; not significant after Holm correction (adjusted p = 0.106) |
| Gold passage → SmolLM2 (oracle) | GPU, quality only | 43.8% | Retrieval accounts for about 6.6 points of loss |
| MiniLM top-1 → extractive reader | GPU, quality only | **58.2%** | Reader is supervised on SQuAD-style training data; generator is zero-shot — a bounded deployment observation, not a general verdict |
| MiniLM top-1 → Qwen2.5-1.5B-Instruct | GPU, quality only | **51.4%** | Second generator; paired +14.2 points vs SmolLM2 (95% CI 10.2 to 18.2; Holm-adjusted p = 6.7 × 10⁻¹¹) |

Corpus scaling (VM CPU, retrieval only): growing the corpus from 447 to
20,958 passages drops MiniLM Recall@1 from 80.2% to 55.6%, BM25 from 84.2%
to 70.0%, and hybrid RRF from 87.8% to 70.8%.

### SciQ replication (experiment 3, GPU, quality only; 500 sampled validation questions)

The extractive reader was **not** fine-tuned on SciQ, which removes the
in-domain training advantage present in the SQuAD comparison (backbone
pretraining exposure cannot be ruled out, and SciQ answers are verbatim
spans in 92.4% of sampled questions, so it remains extractive-friendly).

| Condition | Exact Match | Token F1 |
|---|---:|---:|
| SmolLM2, MiniLM top-1 | **49.0%** | 0.6331 |
| Extractive reader, same MiniLM top-1 chunk | **64.2%** | 0.7529 |
| SmolLM2, gold support | 53.2% | 0.6791 |
| SmolLM2, no retrieval | 20.4% | 0.2981 |
| Qwen2.5-1.5B, SQuAD MiniLM top-1 | 51.4% | 0.6308 |
| Qwen2.5-1.5B, SQuAD gold passage | 62.8% | 0.7538 |

SciQ retrieval Recall@1: BM25 94.0%, hybrid RRF 90.8%, MiniLM 84.8%.
Extractive vs generative on identical SciQ evidence: Holm-adjusted
p = 1.8 × 10⁻⁹ (paper, Section 6.7).
Split by whether the normalised answer string was in the retrieved chunk:
SciQ available (n=416) extractive 77.2% vs generation 57.0%; unavailable
(n=84) extractive 0.0% (near-tautological verbatim-span ceiling) vs
generation 9.5% (no-retrieval 15.5% on the same 84; most successes
parametric). SQuAD: available (n=410) 71.0% / 44.4% SmolLM2 / 62.2% Qwen;
unavailable (n=90) 0.0% / 4.4% / 2.2%. The chunk-size/retriever selection
check is a question-disjoint retrospective replication (0 common question
IDs; 89/452 passages shared, 101/500 selection questions on a shared
passage) — not passage-disjoint or unseen-passage validation.

### Course-material pilot (VM CPU; four slide decks, 175 AI-drafted, author-reviewed questions)

Four decks from the author's own courses (operating systems, software
engineering, entrepreneurship, management; 47 + 28 + 18 + 44 slide units).
Questions were drafted by an AI system from extracted slide text, then all
175 were reviewed by the author against the slides on 24 December 2026
(29 revised: 9 corrections, 14 completeness, 5 wording, 1 multi-slide label)
and the pilot was rerun after revision — they are **not** student or
instructor questions, and no learner was involved. Retrieval credit in the
rerun is strict gold-containing-chunk (the earlier source-slide fallback is
reported only for comparability); 22 list/interleaved gold answers are
strict-impossible, capping strict Recall@k at 87.4%. This
is pilot evidence about components on course material, not evidence of
learner benefit. Slide decks themselves are not redistributed in this
repository; only the authored questions, short gold answer spans, scripts
and results are included.

| Measure (pooled, n=175) | Result |
|---|---:|
| Hybrid strict Recall@1 / @3 / @5 | **70.9% / 85.1% / 86.3%** (dense strict R@1 65.7%, BM25 64.6%; strict-answerable-only n=153 hybrid 81.0% / 97.4% / 98.7%; source-slide hybrid R@1 82.3%) |
| Extractive reader Exact Match / Token F1 | **32.6% / 0.5364** (vs full_answer 29.7% / 0.5198) |
| SmolLM2 Q4_K_M generation, same top-1 slide | **8.0% / 0.2539** (vs full_answer 6.3% / 0.2455) |
| Q4 generation without retrieval | 2.3% / 0.1006 |

### CPU cost profile

| Stage | Hardware | Median latency | Peak memory |
|---|---|---:|---:|
| Query embedding | VM CPU | 2.29–2.68 ms | — |
| Dense retrieval (529 chunks) | VM CPU | 0.05 ms | — |
| BM25 retrieval | VM CPU | 1.94–2.20 ms | — |
| Extractive reader, same-implementation sliding-window decoder (n=500, reader only; reproduces EM 58.2% / F1 0.6993, 500/500 predictions identical to GPU) | VM CPU (shared, contended — not i7, not clean latency) | 287.9 ms median | 322.5 MB (reader-only process; not comparable with full-pipeline figures) |
| Extractive reader, simplified argmax decoder (EM 50.0% on same inputs, −8.2 points vs sliding-window) | VM CPU | 82.78 ms | ~0.93 GB (full pipeline) |
| SmolLM2 Q4_K_M generation | VM CPU (separate run, n=50) | 6,555 ms | ~2.25 GB (combined embedder+generator process) |
| Extractive reader, same-implementation sliding-window decoder (n=500, reader only, pre-retrieved chunks; EM 58.2% / F1 0.6993 reproduced exactly, 500/500 predictions identical to GPU) | **i7 laptop** (4 threads, Windows 11) | **79.88 ms** median (mean 82.52 ms, p95 133.44 ms) | **250.4 MB** peak RSS (reader-only process) |
| Extractive reader, simplified argmax decoder (n=500, reader only; EM 50.0% / F1 0.6211, −8.2 points vs sliding-window at similar latency) | **i7 laptop** (4 threads) | 84.43 ms median (mean 87.49 ms, p95 141.13 ms) | 257.9 MB peak RSS (reader-only process) |
| Extractive reader only, simplified argmax decoder (earlier run) | i7 laptop (n=50, 4 threads) | 133.62 ms (p95 222.01 ms) | 949.6 MB peak RSS (full pipeline; not comparable with reader-only figures) |
| Extractive end-to-end, simplified argmax decoder | i7 laptop (n=50) | 142.14 ms | (same process) |

FP32 generation peak memory on the i7 laptop remains unmeasured (see
`experiments/cpu_profiling/results_i7.json` for why); Q4 generation numbers
are VM-CPU labelled, not laptop numbers.

### Error analysis

Automatic pre-coding of 314 Exact Match failures, with independent AI
second coding of a stratified 100-failure sample: 85% agreement,
Cohen's kappa = 0.79. This is **not** human validation; the taxonomy is
exploratory. See `experiments/diagnostic_gpu/second-coding-summary.md`.

## Repository layout

```
paper/                              Manuscript (paper-final.md)
experiments/
  diagnostic_gpu/                   SQuAD diagnostics (GPU, quality only) + second coding
  experiment2_gpu/                  Top-k, hybrid, extractive reader (GPU, quality only)
  experiment3_gpu/                  SciQ replication + Qwen second generator (GPU, quality only)
  corpus_scaling_cpu/               Retrieval vs corpus size (VM CPU)
  cpu_profiling/                    Stage latency / peak memory (VM CPU + i7 laptop)
  course_pilot/                     Four-deck course-material pilot (VM CPU)
figures/                            Figure sources (.drawio) and generation script
```

## How to reproduce

Each experiment folder contains its script(s), result files and a README or
analysis note stating hardware, sample, seed and caveats. In outline:

1. **SQuAD sample**: 500 validation questions, seed 42, closed corpus of
   447 passages, chunked at 1,024 characters with 128 overlap (529 chunks).
   The diagnostic and experiment-2 scripts under `experiments/diagnostic_gpu/`
   and `experiments/experiment2_gpu/` reproduce the quality comparisons
   (run on a GPU for speed; timings from those runs are GPU timings).
2. **Experiment 3**: `experiments/experiment3_gpu/tinyrag_experiment3_lane1_lane2.py`
   (SciQ lane + Qwen lane; see its README for sampling, pinned revisions,
   checkpointing and statistics). Designed for a Colab T4; quality evidence
   only.
3. **Corpus scaling**: `experiments/corpus_scaling_cpu/scaling_experiment.py`
   (retrieval only; CPU).
4. **CPU profiling**: `experiments/cpu_profiling/cpu_profiling.py` and
   `gen_profiling.py` (the latter needs the official SmolLM2 Q4_K_M GGUF
   file, which is not redistributed here). `results_i7.json` records the earlier
   simplified-decoder laptop run; `results_i7_v3.json` records the
   same-implementation sliding-window + argmax benchmark (n=500,
   reader only) on the i7.
5. **Course pilot**: `experiments/course_pilot/qa_authored*.py` hold the
   authored questions; `run_pilot*.py` run retrieval and both readers.
   These scripts expect locally extracted slide text as input — the decks
   are course material and are intentionally **not** included, so this arm
   is reproducible in method and results, not turnkey without equivalent
   decks.
6. **Figures**: `.drawio` sources in `figures/` plus
   `make_figures_journal_v9.py`.

Model weights, datasets and slide decks are not redistributed; scripts
download public models/datasets (MiniLM, SmolLM2, Qwen2.5, the extractive
reader, SQuAD, SciQ) from their original sources.

## Limitations

- Closed, small corpora sampled from the questions' own supports (SQuAD,
  SciQ); retrieval is easier than over a real document collection. Scaling
  uses same-distribution distractors.
- One 500-question sample per benchmark arm limits power for small
  differences; non-significant contrasts are reported as "no detected
  difference", not equivalence. The hybrid end-to-end gain is not
  significant after Holm correction.
- The SQuAD extractive comparison has a training asymmetry (supervised
  reader vs zero-shot generator, span-answer benchmark); the SciQ arm
  bounds it without removing span-answer favourability.
- The Qwen-vs-SmolLM2 comparison is paired on the same 500 questions,
  but each generator used its native chat template, so template
  differences are part of the measured contrast.
- Error taxonomy is automatic pre-coding with AI second coding only — no
  human evaluation has been done.
- Some absolute CPU costs come from a shared contended VM CPU, not the
  target laptop; on the i7 only the simplified argmax decoder has been
  measured (133.62 ms reader median, n=50), which scores 8.2 EM points below
  the sliding-window implementation behind the 58.2% quality figure, so an
  i7 sliding-window measurement is pending and laptop latency must not be
  paired with headline quality. FP32 generation peak memory on the laptop
  is unmeasured. Peak-memory figures across reader-only, full-pipeline and
  combined-generator processes are not directly comparable.
- The chunk/retriever selection check is a question-disjoint retrospective
  replication, not passage-disjoint validation (89/452 passages shared).
- The course pilot used AI-drafted, author-reviewed questions on four
  single-topic decks with diagram content lost in text extraction; no
  learners or learning outcomes were studied.
- Datasets are not redistributed: SQuAD is CC BY-SA and SciQ is
  CC BY-NC 3.0 (attribution required); obtain both from official sources.
  The supplementary archive excludes datasets and slide text.

## AI-use disclosure

Generative AI tools assisted with literature organisation, experiment
scripting, figure preparation and draft editing, performed the labelled AI
second coding and answer audit, and drafted the course-pilot questions
(author-reviewed against the slides before the rerun).
All experiments were run as described and numbers checked against the
underlying outputs. See the disclosure in `paper/paper-final.md`.

## Citation

If you use this work, please cite the manuscript in `paper/paper-final.md`
(title above). A formal citation will be added if/when the paper is
published.

## License

See `LICENSE` in the repository root. Third-party models and datasets
remain under their own licenses; course slide material is not included.
