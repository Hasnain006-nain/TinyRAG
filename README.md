<div align="center">

# 🔎 TinyRAG

### When is generation worth its cost?

**A component study of retrieval-augmented question answering on a CPU-only laptop — no GPU, no cloud, no hand-waving.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![CPU only](https://img.shields.io/badge/Hardware-CPU--only-success.svg)
![No GPU required](https://img.shields.io/badge/GPU-not%20required-brightgreen.svg)
![Status](https://img.shields.io/badge/Paper-manuscript%20in%20preparation-orange.svg)

[🧪 Experiments](#-experiments) ·
[📊 Results](#-results) ·
[🌳 Repository tree](#-repository-tree) ·
[⚠️ Limitations](#️-limitations-read-these)

</div>

---

Everyone building RAG on a laptop asks *"can it run?"* — that part is
already established. TinyRAG asks the harder, more useful question:

> **On a fixed CPU budget, which components actually earn their cost —
> and which ones can a simpler, cheaper alternative replace?**

So instead of reporting one system score, this project takes a small
offline RAG stack apart piece by piece — dense retrieval, BM25, hybrid
fusion, a lightweight extractive reader, multi-span sentence selection,
and small-model generation — and measures **answer quality and measured
cost side by side**, on benchmarks *and* on real course slides.

## ⚡ TL;DR — the answer in 30 seconds

| Question type | Winner | Evidence |
|---|---|---|
| 📌 Factoid question, answer stated in the passage | **Extractive reader** — more accurate *and* ~80 ms on the target laptop | SQuAD EM **58.2%** vs generation 37.2%¹; course slides **32.6%** vs 8.0% |
| 🧩 Explanation / synthesis / comparison | **Generation — but only just** | Key-point coverage **0.574** vs 0.172 single-span, yet only **+0.083** over near-free multi-span sentence selection (0.492) |
| 🚫 Answer not in the documents | **Neither — this is the deployment blocker** | Abstention **0 / 25**, even under an explicit refusal instruction |

¹ Bounded: the extractive reader is supervised on SQuAD-style data, the
generator is zero-shot, and SQuAD answers are spans by construction.
The SciQ replication (reader *not* fine-tuned there) and the course
pilots exist precisely to bound that caveat. See
[Limitations](#️-limitations-read-these).

**The one-line takeaway:** retrieval is cheap and effective; generation
is the stage whose cost is hardest to justify for extractive questions,
earns a modest residual for non-extractive ones, and must never ship
without a refusal/grounding mechanism this stack does not yet have.

## ✨ Key findings

- 🎯 **Retrieval works, reading is the bottleneck.** On 500 SQuAD
  questions, TinyRAG reaches Recall@1 **80.2%** and EM **37.2%** vs
  **5.4%** with no retrieval — yet even with the *gold* passage supplied,
  EM is only **43.8%**. Retrieval costs ~6.6 points; ~56 points are lost
  at the reading stage.
- 🔀 **BM25 ≈ dense, hybrid ≈ both.** BM25 top-1 generation scores 39.0%
  (no detected difference from dense, not significant); RRF hybrid
  reaches 39.4%, **not significant after Holm correction** (adjusted
  p = 0.106). No equivalence is claimed.
- ✂️ **Extraction beats generation where answers are spans** — SQuAD
  58.2% vs 37.2% on identical evidence, and SciQ **64.2% vs 49.0%**
  where the reader had no in-domain fine-tuning.
- 🤖 **Generator choice matters.** Qwen2.5-1.5B-Instruct scores 51.4% on
  the same SQuAD sample (paired **+14.2 points** vs SmolLM2-1.7B,
  95% CI 10.2–18.2) — part of the reading loss is generator-specific.
- ⏱️ **Priced on the actual laptop.** The same extractive implementation
  behind the 58.2% reran on the target Intel i7-10610U: **79.9 ms**
  median reader latency, **250 MB** peak reader memory, 500/500
  predictions identical — against a **10.98 s** mean generation time for
  the original FP32 generator on the same machine (an indicative
  ~133-fold mean contrast across different stages/precisions, *not* a
  clean same-scope speed-up).
- 🎓 **Same ordering on real course slides.** 175 author-reviewed
  questions over four slide decks: extractive EM **32.6%** vs 4-bit
  quantised generation **8.0%** on identical evidence.
- 🔄 **The ordering reverses for non-extractive questions** — generation
  covers **0.574** of key points vs 0.172 for a single span. But a
  length-matched, model-free multi-span sentence-selection baseline
  reaches **0.492**: most of the headline gap is output structure, and
  generation's residual advantage is **+0.083** (95% CI 0.007–0.159).
- 👤 **A blind human check confirms the AI judge.** One independent
  human evaluator scored 30 anonymised question pairs: generation
  **0.525** vs extraction **0.110** (27 wins / 3 ties / 0 losses),
  human–AI-judge correlation **r = 0.96** — while flagging **19 factual
  errors in 8 of 30** generation answers and none in the extractive spans.
- 🚨 **It never says "I don't know."** On 25 unanswerable course
  questions the system abstained **0 times**, even when explicitly
  instructed to refuse, answering unsupported by the slides every time.

## 🏗️ Architecture

```mermaid
flowchart LR
    Q["❓ Question"] --> R{"🔎 Hybrid retrieval<br/>BM25 + all-MiniLM-L6-v2<br/>(RRF fusion)"}
    R -->|"top-1 / top-3 chunks"| C{"🧭 Reader choice<br/>(the studied decision)"}
    C -->|"factoid, span answer"| E["✂️ Extractive reader<br/>58.2% EM · ~80 ms on i7"]
    C -->|"near-free baseline"| M["🧩 Multi-span sentence<br/>selection · 0.492 coverage"]
    C -->|"explain / synthesise / compare"| G["🤖 Small-model generation<br/>SmolLM2-1.7B / Qwen2.5-1.5B<br/>0.574 coverage · seconds"]
    E --> A["✅ Answer"]
    M --> A
    G --> A
    G -.->|"⚠️ 0/25 abstention:<br/>refusal mechanism required"| A
```

**Stack:** `all-MiniLM-L6-v2` dense retrieval (384-d) + BM25 + reciprocal
rank fusion · extractive reader `deepset/minilm-uncased-squad2`
(sliding-window span decoding, ONNX on CPU) · generators
`SmolLM2-1.7B-Instruct` (original system; Q4_K_M in the course pilot)
and `Qwen2.5-1.5B-Instruct` (second-generator arm) · 1,024-character
chunks, 128 overlap · greedy decoding, verbatim shortest-answer prompt.

> 🧭 **Hardware labels matter here.** Every number is labelled by where
> it was measured — **i7 laptop** (target machine), **VM CPU** (shared,
> contended), or **GPU / Colab T4** (answer quality only, *never* CPU
> latency or memory evidence). GPU quality is never dressed up as CPU
> cost.

## 📊 Results

### Benchmarks — SQuAD & SciQ (n = 500 each, closed corpora)

| Condition | Hardware | Exact Match | Note |
|---|---|---:|---|
| No retrieval (SmolLM2) | i7 / GPU diagnostic | 5.4% | Retrieval is doing the heavy lifting |
| MiniLM top-1 → SmolLM2 | **i7 laptop** | **37.2%** | Recall@1 80.2%; mean generation 10.98 s/q |
| BM25 top-1 → SmolLM2 | GPU, quality only | 39.0% | No detected difference (ns) |
| Hybrid RRF top-1 → SmolLM2 | GPU, quality only | 39.4% | +2.2 pts, Holm-adjusted p = 0.106 (ns) |
| Gold passage → SmolLM2 (oracle) | GPU, quality only | 43.8% | Retrieval ≈ 6.6 pts of loss; reading ≈ 56 |
| MiniLM top-1 → extractive reader | GPU, quality only | **58.2%** | Supervised reader vs zero-shot generator¹ |
| MiniLM top-1 → Qwen2.5-1.5B | GPU, quality only | **51.4%** | Paired +14.2 pts vs SmolLM2 |
| SciQ: SmolLM2 top-1 | GPU, quality only | 49.0% | Reader not fine-tuned on SciQ ↓ |
| SciQ: extractive, same chunk | GPU, quality only | **64.2%** | Holm-adjusted p = 1.8 × 10⁻⁹ vs generation |

Corpus scaling (VM CPU, retrieval only): growing 447 → 20,958 passages
drops Recall@1 from 80.2% → 55.6% (MiniLM), 84.2% → 70.0% (BM25),
87.8% → ~70.6% (hybrid). Dense retrieval degrades fastest; BM25's
strength partly reflects SQuAD's lexical overlap.

### Course material — four slide decks, author-reviewed questions

| Pilot | Extractive | Generation | No retrieval |
|---|---:|---:|---:|
| 📌 Extractive-style, 175 questions (EM) | **32.6%** | 8.0% (Q4) | 2.3% |
| 🧩 Non-extractive, 75 answerable (key-point coverage) | 0.172 single-span · **0.492 multi-span** | **0.574** | 0.428 |
| 👤 Blind human scoring, 30 of the 75 (coverage) | 0.110 | **0.525** | — |
| 🚫 Unanswerable, 25 questions (abstention) | — | **0 / 25** | 0 / 25 |

Hybrid strict Recall@1 on the 175-question pilot: **70.9%** pooled
(81.0% among the 153 strict-answerable questions). Questions were
AI-drafted, then **all** reviewed by the author against the slides
(175-question set: 29 revised; 100-question non-extractive set: 15
corrected) — they are not student questions, and no learner benefit is
claimed.

### ⏱️ Measured cost

| Stage | Hardware | Median latency | Peak memory |
|---|---|---:|---:|
| Query embedding + retrieval | VM CPU | low single-digit ms | — |
| Extractive reader, sliding-window (n = 500, reader only) | **i7 laptop** | **79.9 ms** (p95 133.4 ms) | **250 MB** |
| Extractive reader, simplified argmax (n = 500) | i7 laptop | 84.4 ms — but EM 50.0%, −8.2 pts | 258 MB |
| SmolLM2 Q4_K_M generation (n = 50) | VM CPU | 6,555 ms | ~2.25 GB combined process |
| SmolLM2 FP32 generation (n = 500, mean) | **i7 laptop** | **10.98 s mean** | unmeasured (see paper §6.8) |

Reader-only, full-pipeline and combined-process memory figures measure
different scopes and are **not** directly comparable; the paper keeps
every caveat attached to its number.

## 🧪 Experiments

| Folder | What it answers | Hardware |
|---|---|---|
| [`experiments/diagnostic_gpu/`](experiments/diagnostic_gpu/) | Where is quality lost — retrieval or reading? Error taxonomy + AI second coding | GPU, quality only |
| [`experiments/experiment3_gpu/`](experiments/experiment3_gpu/) | Does it replicate? SciQ + Qwen second generator | GPU, quality only |
| [`experiments/cpu_profiling/`](experiments/cpu_profiling/) | What does each stage actually cost? incl. `results_i7_v3.json` | VM CPU + **i7 laptop** |
| [`experiments/course_pilot/`](experiments/course_pilot/) | Does the ordering hold on real course slides? (175 questions) | VM CPU |
| [`experiments/course_nonextractive/`](experiments/course_nonextractive/) | What if answers can't be copied? Multi-span baseline + blind human eval | VM CPU |
| [`figures/`](figures/) | Journal figure sources (`.drawio`) + generation script | — |

## 🌳 Repository tree

```text
TinyRAG/
├── 📄 README.md                  ← you are here
├── 📄 MANIFEST.md                ← file-by-file inventory
├── 🧪 experiments/
│   ├── diagnostic_gpu/           ← SQuAD diagnostics + error second-coding
│   ├── experiment3_gpu/          ← SciQ replication + Qwen arm
│   │   └── tinyrag_experiment3_lane1_lane2.py
│   ├── cpu_profiling/            ← latency / memory, VM CPU + i7 laptop
│   │   ├── cpu_profiling.py
│   │   ├── gen_profiling.py
│   │   └── results_i7_v3.json    ← same-implementation i7 benchmark
│   ├── course_pilot/             ← 175-question slide pilot (v2 = author-reviewed)
│   │   ├── qa_authored*.py       ← authored questions
│   │   └── run_pilot_v2.py       ← retrieval + both readers
│   └── course_nonextractive/     ← 100-question non-extractive pilot
│       ├── qa_nonextractive_100.json
│       ├── score_and_analyse.py
│       ├── multispan_judgements.json
│       └── human_eval_30_scores.csv   ← blind human scoring (anonymous)
└── 🎨 figures/
    ├── Figure1…Figure5 *.drawio  ← editable figure sources
    └── make_figures_journal_v9.py
```

## 🚀 Quickstart / reproduce

```bash
git clone https://github.com/Hasnain006-nain/TinyRAG.git
cd TinyRAG
```

1. **Start with the results above**, then inspect the experiment folders —
   each ships its summary, seeds, statistics and bounds next to the
   script that produced them. The manuscript itself is not included in
   this repository.
2. **Inspect results without running anything:** each `experiments/*/`
   folder ships its summary/result JSON and CSV files next to the script
   that produced them, with hardware and caveats stated in its README or
   analysis note.
3. **Rerun an arm:** entry points are
   `experiments/experiment3_gpu/tinyrag_experiment3_lane1_lane2.py`
   (designed for a Colab T4; quality evidence only),
   `experiments/cpu_profiling/cpu_profiling.py` and `gen_profiling.py`
   (the latter needs the official SmolLM2 Q4_K_M GGUF, not redistributed
   here), `experiments/course_pilot/run_pilot_v2.py`, and
   `experiments/course_nonextractive/score_and_analyse.py`.
   Install the Python packages each script imports (NumPy, psutil,
   ONNX Runtime, Transformers / llama.cpp where used); public models and
   datasets are downloaded from their original sources by the scripts.
4. **Course pilots:** scripts expect locally extracted slide text. The
   decks are course material and are intentionally **not** included, so
   those arms are reproducible in method and results, not turnkey
   without equivalent decks.

**Datasets & licences:** SQuAD (CC BY-SA) and SciQ (CC BY-NC 3.0) are
**not** redistributed here — obtain them from their official sources
with attribution. Model weights and slide decks are likewise not
included; third-party models/datasets remain under their own licences.

## ⚠️ Limitations (read these)

- **Closed, small corpora** sampled from the questions' own supports;
  retrieval is easier than over a real document collection. One
  500-question sample per benchmark arm limits power — non-significant
  contrasts are "no detected difference", never equivalence.
- **Training asymmetry** in the headline extractive comparison
  (SQuAD-supervised reader vs zero-shot generator on span-answer
  questions). SciQ and the course pilots bound it; they do not erase
  span-answer favourability.
- **Non-extractive coverage is AI-judged** on AI-authored,
  author-reviewed questions; the blind human check (one evaluator,
  30/75 questions, generation vs single-span only) confirms the ordering
  but is not inter-rater reliability, and the multi-span residual
  (+0.083) is not human-scored.
- **No learners were studied.** Course pilots are component evidence on
  slide material, not evidence of learning benefit. One university,
  four decks, one topic each; diagram content was lost in text extraction.
- **Cost scopes differ.** Reader-only vs full-pipeline vs combined
  process; VM CPU values are contention-inflated; FP32 generation peak
  memory on the laptop is unmeasured; no end-to-end sliding-window
  latency is claimed.
- **Error taxonomy** is automatic pre-coding with AI second coding
  (85% agreement, κ = 0.79) — exploratory, not human-validated.
- The chunk/retriever selection check is a **question-disjoint**
  retrospective replication, not passage-disjoint validation
  (89/452 passages shared).

## 📝 Paper status & AI-use disclosure

The accompanying manuscript — *"When Is Generation Worth Its Cost? A
Component Study of Retrieval-Augmented Question Answering for a
CPU-Only Laptop"* — is a **manuscript in preparation** and is **not
included in this repository**. It will be shared after publication, or
on request. It has not been published; no venue acceptance is claimed
anywhere in this repository. This repository contains the experiments,
results and figure sources behind it.

Generative AI tools assisted with literature organisation, experiment
scripting, figure preparation and draft editing, performed the labelled
AI second coding / judging, and drafted the course-pilot questions
(author-reviewed against the slides before reruns). All experiments were
run as described and numbers checked against the underlying outputs.
Full disclosure will accompany the manuscript.

## 📚 Citation

```bibtex
@misc{haider2026tinyrag,
  author       = {Hasnain Haider},
  title        = {When Is Generation Worth Its Cost? A Component Study of
                  Retrieval-Augmented Question Answering for a CPU-Only Laptop},
  year         = {2026},
  howpublished = {Manuscript in preparation},
  url          = {https://github.com/Hasnain006-nain/TinyRAG}
}
```

## 👤 Author

**Hasnain Haider** — Albukhary International University, Alor Setar, Malaysia

[GitHub](https://github.com/Hasnain006-nain) ·
[LinkedIn](https://www.linkedin.com/in/hasnain-machinelearning-engineer/) ·
[Portfolio](https://hasnain-portfolio-snowy.vercel.app)

## 📜 Licence

MIT — see [`LICENSE`](LICENSE). Third-party models and datasets remain
under their own licences; course slide material is not included.

---

<div align="center">

*Retrieval is cheap. Generation is a budget decision. Measure both.* 🔎

</div>
