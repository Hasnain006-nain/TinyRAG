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

Questions were authored by Muse, an AI system, from extracted slide text
only (`qa_authored*.py`, `course_qa_*.json`), each with a short gold answer
span and source slide. They are not student or instructor questions; no
learner was involved. This is pilot evidence about components on course
material, **not** evidence of learner benefit.

## Method in brief

- Administrative, title, closing and copyright slides excluded.
- Text extracted per slide; diagram/table content that exists only as
  images is lost, most strongly in the entrepreneurship deck.
- Chunking 1,024 characters / 128 overlap per slide; every slide is shorter
  than 1,024 characters, so chunks coincide with slide units — this pilot
  does not test chunking.
- Retrieval: dense MiniLM, BM25, hybrid RRF. Gold = chunk from the source
  slide containing the normalised gold answer (fallback: any chunk from
  that slide).
- Readers received the dense MiniLM top-1 slide: extractive reader (ONNX,
  best span ≤30 tokens) and SmolLM2-1.7B-Instruct GGUF Q4_K_M (greedy,
  verbatim prompt, ≤32 tokens), plus Q4 generation without retrieval.

## Pooled results (n=175, from `pilot_combined_summary.json`)

| Measure | Result |
|---|---:|
| Dense Recall@1 / @3 / @5 | 74.3% / 88.0% / 95.4% |
| BM25 Recall@1 / @3 / @5 | 73.1% / 92.6% / 97.1% |
| Hybrid Recall@1 / @3 / @5 | **81.7%** / 97.7% / 98.9% |
| Extractive Exact Match / Token F1 | **28.6% / 0.5208** |
| Q4 generation (top-1) EM / F1 | **7.4% / 0.2486** |
| Q4 no-retrieval EM / F1 | 1.1% / 0.0966 |

Per-deck summaries: `pilot_summary*.json`. Per-question records (question,
short gold span, retrieval ranks, reader predictions and scores):
`pilot_per_question*.csv`.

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
