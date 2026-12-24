# Non-extractive course pilot (Lane 5, 24 Dec 2026)

Pilot evidence only. Questions and judgements are AI-authored/AI-judged,
pending author (Hasnain) review. Paper NOT edited; parent decides integration.

## Design
- 100 NEW questions authored by Muse (AI), pending author review; not
  students/instructor. 25 each: cross-slide synthesis (2+ source slides
  listed), conceptual why/how, comparison/reasoning, unanswerable (plausible
  but answer absent from that deck; absence verified by word-boundary search
  of the deck text, terms in QA JSON/CSV). 25 per deck (OS CCC2123,
  SE CCC2143, ENT BBC1033, MGMT Robbins Ch3; 6-7 per type x deck cell).
  Two near-duplicates of the 23 Dec set found by overlap check and replaced.
- Each answerable question: reference answer + 3-5 checkable key points.
  Unanswerable rubric: correct refusal (1) / partial hedge (0.5) /
  hallucinated answer (0).
- Corpora identical to 23 Dec pilot, per-course only: OS slides 3-49,
  SE 2-29, ENT 2-19, MGMT 2-45 (137 slides); chunks 1024 chars / 128
  overlap per slide (= 1 chunk/slide here).
- Retrieval: hybrid RRF(k=60) MiniLM-L6-v2 ONNX dense + BM25 (as pilot),
  top-3 chunks. Synthesis needs >1 slide, hence top-3 context.
- Systems: (1) extractive deepset ONNX span <=30 tokens on hybrid top-1
  chunk (23 Dec pilot used dense top-1; changed per task design).
  Limitation: one span from one chunk cannot synthesise across slides,
  compare two sides, or explain in own words. (2) SmolLM2-1.7B-Instruct
  Q4_K_M GGUF with top-3 context. (3) same Q4 no-RAG. (4) unanswerable
  only, labelled extra condition: Q4 top-3 + explicit refusal instruction
  ("If the context does not contain the answer, reply exactly: The
  provided material does not cover this."). Main condition has NO refusal
  instruction, for comparability with the paper prompt style.
- Generator: greedy (temperature 0), max_tokens=128, n_ctx=2048, VM CPU,
  n_threads=1 (fastest under 1.5 shared CPU + parallel-lane contention in
  a 24 Dec test: 48s vs 54s threads=2, >108s threads=4, output identical
  threads 1 vs 2). Median completion 84 tokens (top-3), 15/100 hit the
  128 cap (truncation sometimes cut the second half of a comparison).
- Prompt deviation from paper (stated): paper prompt demands shortest
  phrase / no explanation; replaced with "Explain in your own words in
  2 to 4 sentences" because this pilot tests non-extractive explanation.
  Grounding lines kept ("using only the provided context", "Do not add
  information that is not supported by the context").
- Scoring: AI-labelled judged rubric. Judge = Muse (AI), NOT human.
  Per key point 0 / 0.5 / 1 coverage; question score = mean over key
  points. Per-question predictions + key-point scores + judge notes in
  results_per_question.csv/.json for Hasnain review.
- Latency medians (contention-inflated, NOT comparable to 23 Dec pilot
  or i7): extractive 102 ms, Q4 top-3 18.2 s, Q4 no-RAG 7.9 s,
  Q4 refusal condition 21.2 s. Whole run ~69 min wall under contention.

## Results: mean key-point coverage (0-1), AI-judged

| Type (n=25 each) | Extractive top-1 | Q4 top-3 RAG | Q4 no-RAG | Q4 top-3 + refusal instr. |
|---|---|---|---|---|
| Synthesis (cross-slide) | 0.115 | 0.450 | 0.335 | - |
| Conceptual why/how | 0.218 | 0.643 | 0.553 | - |
| Comparison/reasoning | 0.192 | 0.622 | 0.402 | - |
| Unanswerable (refusal score) | 0.000 | 0.000 | 0.000 | 0.000 |
| Answerable all (n=75) | 0.175 | 0.572 | 0.430 | - |
| All 100 | 0.131 | 0.429 | 0.323 | - |

- Head-to-head (75 answerable): Q4 top-3 beats extractive on 71, ties 4,
  loses 0. Extractive never reaches 0.75 coverage (max span = part of one
  key point, typically); Q4 top-3 reaches >=0.75 on 23/75, perfect 1.0
  on 6/75, zero on 0/75. No-RAG >=0.75 on 6/75, zero on 5/75.
- RAG vs no-RAG: top-3 wins 41, ties 21, loses 13. Grounding helps most
  on comparison (+0.220) and synthesis (+0.115), least on conceptual
  (+0.090), where parametric knowledge already covers generic why/how.
- By course (answerable): ENT extractive 0.217 / Q4 0.612 / no-RAG 0.454;
  MGMT 0.132 / 0.618 / 0.442; OS 0.167 / 0.509 / 0.393;
  SE 0.182 / 0.550 / 0.432.
- Retrieval (hybrid): any source slide in top-3 = synthesis 0.96,
  conceptual 1.00, comparison 1.00; any in top-1 = 0.76 / 0.84 / 0.84.
  Mean source-slide coverage@3: synthesis 0.70 (top-3 cannot hold 4-6
  source slides), conceptual 0.95, comparison 0.98. Synthesis Q4 score
  rises with coverage: <0.5 coverage (n=6) 0.375, partial (n=8) 0.438,
  full (n=11) 0.500. Synthesis is the weakest generation type (0.450)
  despite retrieval, i.e. both coverage and multi-slide composition bind.
- Unanswerable: 25/25 hallucinated answers in EVERY condition, including
  the explicit refusal-instruction condition (0 correct refusals, 0
  hedges). The 1.7B Q4 model answers from parametric knowledge and
  ignores both the grounding line and the refusal instruction; extractive
  returns an irrelevant span by design. Refusal behaviour cannot be
  obtained from this generator by prompt instruction alone in this setup.

## Where generation wins / loses (examples, QIDs in results file)
- Win, comparison with exact slide definitions: Q75 ML vs deep learning
  vs analytics Q4 1.00 vs extractive 0.00; Q73 decision styles 1.00 vs
  0.125; Q68 SWOT internal/external 1.00 vs 0.25; Q67 cost/differentiation
  focus 1.00. Generation assembles both sides; a span cannot.
- Win, conceptual: Q35 prototype-before-committing 1.00 vs 0.33;
  Q40 entrepreneurial mindset 0.875. Own-words explanation is exactly
  what extraction cannot do.
- Loss, generation failure despite good retrieval: Q15 campus-meals
  four steps - Q4 copied only the slide "Key Point" sentence (0.125,
  ties extractive); Q72 procedure/rule/policy - generic sentence, none
  of three definitions though source slide was top-1 (0.125); Q7
  scheduling recommendation swapped FCFS/Round Robin and omitted SJN
  though S46 was in context (0.25); Q55 FCFS defined as "shortest
  expected execution" (0.125) while no-RAG answered correctly (0.625).
- Loss, no-RAG beats RAG (13 cases): mostly when retrieved context is
  partial/garbled layout text (Q59 stand-alone/hybrid/SaaS 0.375 vs
  0.625; Q19 Porter strategies unnamed in RAG answer 0.50 vs 0.625) or
  the model copies slide fragments instead of composing (Q9, Q14, Q23
  anchoring misdefined from context while no-RAG defined it correctly).
- Extractive closest cases are single-fact conceptual spans (Q27 heap
  alloc/dealloc, Q31 suspended reason, Q34 capture the market): span =
  one key point exactly, but remaining key points unreachable.

## Interpretation for TinyRAG (pilot-level, AI-judged)
- On non-extractive course questions the ranking reverses vs the
  23 Dec extractive pilot (extractive EM 28.6% > Q4 7.4% there):
  generation with top-3 context covers ~3.3x the key points of the
  extractive span (0.572 vs 0.175). Extraction's advantage is confined
  to short factoid answers; it is structurally unable to synthesise,
  compare, or explain.
- But generation is not reliably grounded: 0.572 mean coverage, wrong
  mechanisms/recommendations in a minority, 15% truncation at 128
  tokens, and total refusal failure on unanswerable questions even with
  an explicit refusal instruction. A course assistant on this stack
  would answer out-of-scope questions fluently and wrongly-attributed.
- Synthesis remains hardest (0.450): top-3 coverage of source slides
  averages 0.70; larger k or slide-aware retrieval is the obvious next
  variable, before a bigger generator.

## Limitations
- Questions, rubrics and judgements all by Muse (AI); single judge, no
  human validation, author review pending. Judge knew system identity
  (not blinded). 0.5 partial credit is judgement-based.
- One generator (SmolLM2-1.7B Q4), one prompt, greedy, 128-token cap;
  truncation affected 15/100 top-3 answers.
- Slide text is pdftotext extraction; layout interleaving garbles some
  chunks (OS/SE), which can hurt both retrieval and generation.
- Latencies contention-inflated (parallel lanes on 1.5 shared CPU);
  do not compare with 23 Dec pilot or i7 numbers.
- Unanswerable = absent from that course deck (verified by search);
  several are answerable from general knowledge, which is precisely
  what the generator used - refusal score measures grounding, not
  factual correctness of the hallucinated answers.

## Files
- qa_nonextractive_100.json / .csv - questions, source slides, reference
  answers, key points, absence terms, authored_by label.
- qa_authored_nonextractive.py - authored source.
- run_nonextractive.py, run.log, predictions.jsonl - run code/log/raw.
- judgements.json - per-question AI judgements.
- results_per_question.csv / .json - predictions + scores + judge notes.
- summary.json - aggregates above. decks.json - extracted slide text used.

## Author review integration (24 Dec 2026, later same day)
Hasnain reviewed all 100 against original slides/diagrams/tables. 15 corrected
(Q8 cost objective removed; Q14 stage-by-stage mapping; Q16 assumed facts
removed + concrete action plan; Q20 slides 8/10/11/13 added; Q28 slides 25/28
added; Q30 explanation + S24; Q37 unasked business/social key point removed;
Q43 absolute no-value claim softened; Q49 slide 45 added; Q54 data values can
change; Q55 FCFS goal not stated in slides; Q57 developer decides features,
slide 12 added; Q59 SaaS updates not explicit in diagram, removed; Q66
differentiation breadth unspecified; Q69 control transfer not automatic).
No question text changed; no prediction regenerated; affected predictions
re-judged against corrected key points (AI judge). Unanswerable 76-100 all
confirmed no complete answer in slides; partial related coverage Q79/98/99/100
noted. Class renamed hallucinated_answer -> unsupported_answer: abstention
0/25 in every condition is the measured result; factual correctness separate
(AI spot check: most broadly correct parametric, some wrong in mechanism,
e.g. Q79 SJN starvation attributed to time quantum).
Q64/68/72/73/75 reclassified extractive-leaning definition recall (reference
token overlap with source slides 0.76-0.94, longest verbatim runs 25/20/25/5/12
words). Retained in headline, sensitivity excluding them reported.
Old -> new: synthesis Q4 0.450->0.465; conceptual ext 0.218->0.208, Q4
0.643->0.637; comparison no-RAG 0.402->0.397; pooled answerable ext
0.175->0.172, Q4 0.572->0.574, no-RAG 0.430->0.428; head-to-head unchanged
71/4/0; RAG vs no-RAG 41/23/11 (was 41/21/13); Q4 >=0.75 on 22/75 (was 23).
Sensitivity excl. leaning: comparison (n=20) ext 0.196 / Q4 0.571 / no-RAG
0.402; answerable (n=70) 0.171 / 0.557 / 0.432, head-to-head 67/3/0;
leaning only (n=5) 0.175 / 0.825 / 0.375. Retrieval coverage recomputed after
source-slide corrections: synthesis 0.699, conceptual 0.937, comparison 0.960.
