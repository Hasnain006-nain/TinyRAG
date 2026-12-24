# Course-material pilot

**Hardware: shared VM CPU** (readers and retrieval). Not the i7 laptop, not
FP32 generation, not GPU.

A bounded pilot asking whether the component ordering found on SQuAD/SciQ
appears on real course slides. Four decks from the author's own courses,
searched separately per deck, pooled over 175 questions:

| Deck (generic description) | Slides | Slide units used | Questions |
|---|---:|---:|---:|
| Operating systems — process description and control | 50 | 47 | 50 |
| Software engineering — introductory chapter | 31 | 28 | 50 |
| Entrepreneurship and small business (text-sparse) | 20 | 18 | 25 |
| Management — decision-making process | 46 | 44 | 50 |

Questions were drafted by Muse, an AI system, from extracted slide text
only (`qa_authored*.py`, `course_qa_*.json`), each with a short gold answer
span and source slide. All 175 were then reviewed by the author against the
original slides on 24 December 2026 (146 correct, 29 revised: 9 corrections,
14 completeness, 5 wording, 1 multi-slide label for Q175, slides 17–19) and
the pilot was rerun after revision (`course_qa_*_v2.json`,
`pilot_summary_v2.json`, `CHANGELOG_QA_v2.md`). They are not student or
instructor questions; no learner was involved. This is pilot evidence about components on course
material, **not** evidence of learner benefit.

## Method in brief

- Administrative, title, closing and copyright slides excluded.
- Text extracted per slide; diagram/table content that exists only as
  images is lost, most strongly in the entrepreneurship deck.
- Chunking 1,024 characters / 128 overlap per slide; every slide is shorter
  than 1,024 characters, so chunks coincide with slide units — this pilot
  does not test chunking.
- Retrieval: dense MiniLM, BM25, hybrid RRF. Primary (v2) credit is strict:
  a retrieved chunk counts only if it contains the normalised `gold_answer`
  (any slide), except Q175 where any of slides 17–19 counts. The v1 fallback
  (any chunk from the source slide when the gold was non-contiguous; 26/175
  golds) made v1 retrieval exactly source-slide retrieval, so v2 also reports
  source-slide and strict-answerable-only (n=153) rates. 22 reviewed-correct
  list/interleaved golds are strict-impossible, capping strict Recall@k at
  87.4%. `gold_answer` is the verbatim span scored primarily; `full_answer`
  is the author's complete answer, scored secondarily.
- Readers received the dense MiniLM top-1 slide: extractive reader (ONNX,
  best span ≤30 tokens) and SmolLM2-1.7B-Instruct GGUF Q4_K_M (greedy,
  verbatim prompt, ≤32 tokens), plus Q4 generation without retrieval.

## Pooled results (n=175, post-review rerun, from `pilot_summary_v2.json`)

| Measure | Result |
|---|---:|
| Dense strict Recall@1 / @3 / @5 | 65.7% / 76.6% / 83.4% |
| BM25 strict Recall@1 / @3 / @5 | 64.6% / 80.6% / 84.6% |
| Hybrid strict Recall@1 / @3 / @5 | **70.9% / 85.1% / 86.3%** |
| Hybrid strict, answerable-only (n=153) R@1 / @3 / @5 | 81.0% / 97.4% / 98.7% |
| Hybrid source-slide Recall@1 / @3 / @5 | 82.3% / 97.7% / 98.9% |
| Extractive Exact Match / Token F1 | **32.6% / 0.5364** (vs full_answer 29.7% / 0.5198) |
| Q4 generation (top-1) EM / F1 | **8.0% / 0.2539** (vs full_answer 6.3% / 0.2455) |
| Q4 no-retrieval EM / F1 | 2.3% / 0.1006 |

Per deck (hybrid strict R@1 [source-slide]; extractive EM/F1; Q4 EM/F1;
no-retrieval EM/F1): OS 62.0 [74.0], 26.0/0.5264, 14.0/0.3548, 6.0/0.1622;
SE 64.0 [88.0], 22.0/0.4904, 6.0/0.2300, 0.0/0.1066; Mgmt 78.0 [80.0],
46.0/0.5874, 4.0/0.1502, 2.0/0.0721; Ent 88.0 [92.0], 40.0/0.5462,
8.0/0.3070, 0.0/0.0662.

Generator disclosure: retrieval and extraction were fully rerun for all 175.
Changed generator prompts were regenerated; unchanged deterministic
predictions were carried over only where question and dense top-1 chunk were
verified identical (151 carried, 24 regenerated, of which 18 unchanged-prompt
regenerations were byte-identical). This is not claimed as full regeneration.
Rerun latency medians are not reported (shared-VM contention).

Per-deck summaries: `pilot_summary*_v2.json`. Per-question records (question,
short gold span, retrieval ranks, generator predictions and scores;
`extractive_pred` stripped so no slide span text is redistributed):
`pilot_per_question*_v2.csv`. Pre-review v1 files are retained for provenance
and must not be quoted as current results.

## Copyright note

The slide decks themselves and extracted slide text are **not** included in
this repository. What is included is the authored question set with short
gold answer spans (longest gold span: 16 words) and short reader
predictions, consistent with the manuscript statement that no slide text is
reproduced beyond short gold answer spans in the archived evaluation
record. Consequently `run_pilot*.py` cannot be re-run turnkey from this
repository alone: they expect locally extracted slide text files as input.
Method, questions and results are fully recorded here; reproduction
requires equivalent decks supplied by the reproducer.
