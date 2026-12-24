# Course pilot QA v2 — changelog (24 Dec 2026)

Hasnain personally reviewed all 175 AI-authored questions against the original
slides: 146 correct. This v2 applies his corrections: 9 must-fix, 14 incomplete,
5 ambiguous, Q175 multi-slide label (29 items touched, 146 unchanged).
Question numbering: OS Q1–50, SE Q51–100, Mgmt Q101–150, Ent Q151–175.

## Schema rule applied
- `gold_answer` = verbatim span (contiguous in the layout-extracted source
  chunk where feasible). EM/F1 primary scoring and strict retrieval credit use it.
- `full_answer` = Hasnain's complete corrected/expanded answer. EM/F1 vs
  full_answer reported secondarily. Where full_answer is a paraphrase or is
  column-interleaved in extraction, that is disclosed per item in
  `correction_note` / `verbatim_status` in the v2 JSON. EM is never made
  impossible silently (see Q71, Q175, and the 22 strict-impossible items below).
- Unchanged items: question/gold identical to v1, `full_answer = gold_answer`,
  category `unchanged_reviewed_correct`. Old question/gold kept in
  `old_question` / `old_gold_answer` for every item.

## Fallback verification (v1 bug, confirmed in code)
All four v1 runners (`run_pilot.py`, `run_pilot_se.py`, `run_pilot_mgmt.py`,
`run_pilot_ent.py`) contain:

```python
def gold_chunks(ans, slide):
    g = [j for j,(sl,c) in enumerate(chunks) if sl==slide and norm(ans) in norm(c)]
    return g or [j for j,(sl,c) in enumerate(chunks) if sl==slide]
```

i.e. if the normalized gold was not in the source-slide chunk, **any chunk from
the source slide counted as relevant**. Every deck has exactly 1 chunk per
slide (1024-char chunks; OS 47/47, SE 28/28, Mgmt 44/44, Ent 18/18), so v1
retrieval was exactly **source-slide retrieval** for every question.

Affected in v1: **26/175 questions** had gold not contiguous in the source
chunk (OS 7: Q16,25,26,44,45,48,49; SE 16: Q51,58,60,67,68,70,71,86,88,92,94,
95,97,98,99,100; Mgmt 1: Q129; Ent 2: Q161,175). Mostly list answers spanning
bullets and multi-column slides interleaved by `pdftotext -layout`.
Fallback credit actually received in v1 (of the 26): dense R@1 21, R@3 24,
R@5 26; BM25 20/24/26; hybrid 24/26/26. So v1 hybrid R@1 81.7% would have been
68.0% under strict gold-containing-chunk credit with v1 golds (68.6% if the
Q175 any-of-17–19 exception is also applied retrospectively; its top-1 was
slide 17). Extractive EM on those 26 in v1 was 0/26 (span not in context);
Q4 generator EM was 2/26.

## v2 retrieval definition (fix)
Credit iff a retrieved chunk **contains the normalized gold_answer** (any
slide), except labelled multi-slide Q175: any of slides 17–19 counts.
Source-slide retrieval (= v1 definition) and strict-among-answerable rates are
also reported for honest comparison.
After v2 span fixes (Q51, Q58, Q92 shortened to contiguous spans; Q175
exception), **22 items remain strict-impossible** because their (unchanged,
reviewed-correct) gold is a list / interleaved phrase contained in no chunk:
Q16,25,26,44,45,48,49,60,67,68,70,71,86,88,94,95,97,98,99,100,129,161.
Strict R@k ceiling is therefore 153/175 = 87.4%. These golds were NOT
rewritten beyond Hasnain's corrections; parent may either report
strict + answerable-only + source-slide together, or approve span-normalising
those 22 golds (full_answer preserving the list) in a v3.

## Corrections applied (all verified against slides_*.txt / deck PDFs)
Must-fix 9:
- Q4 full "When it is loaded into memory." gold span "until it is loaded into memory" (full wording not verbatim).
- Q5 gold/full "A process." (verbatim slide title).
- Q54 question -> "What customer-related problem can occur in software development?" gold "does not fulfill the needs of the customer".
- Q55 full Hasnain sentence (supported paraphrase); gold verbatim "Hard to extend and improve: adding functionality later can be near impossible".
- Q58 full "A wise person avoids a problem." gold span "wise person avoids it" (slide quote; pronoun resolved).
- Q78 full adds Facebook example; gold definition span verbatim.
- Q80 gold/full "On the vendor's servers." (verbatim; old gold was diagram labels).
- Q128 question -> "How readily available is information for programmed decisions?" gold "Readily available" (Exhibit 3-6).
- Q148 full Hasnain sentence (supported paraphrase); gold verbatim strengths/risks span.

Incomplete 14 (missing detail added to full_answer; gold expanded verbatim
where contiguous): Q31 disk-data-not-available, Q42 pre-emptive time quantum
(gold span stops before interleaved qualifier), Q43 base/limit registers
(interleaved, old span kept), Q47 fairness (gold expanded), Q51 reasonably
easy to understand/modify/maintain (gold span "software: reliable"; full
visually verbatim, interleaved), Q59 also study of such (engineering)
approaches — slide says "such approaches", wording variant flagged; gold kept
shorter because full span ~30 words hits extractive 30-token cap, Q66
tools/methods/theories (interleaved, old span kept), Q82 three vision
questions — slide exact wording differs slightly ("What is the product to be
developed? Who are the target customers and users? Why should customers buy
this product?"), Hasnain wording supported in substance, Q125 ambiguous/
incomplete (gold expanded), Q138 losing objectivity (gold expanded), Q141
once outcome known (gold expanded), Q142 sophisticated data processing (gold
expanded), Q147 meaningful patterns in a dataset (gold expanded, slide "data
set"), Q152 small-business owner wants to make a living (contrast in full;
old span kept).

Ambiguous 5:
- Q20 question now specifies dynamic allocation vs stack frames; gold "The heap".
- Q23 "give things back" replaced: "What ordering principle does the stack follow for managing function calls and local variables?" gold LIFO.
- Q71 question clarified; full explains preparatory-work assumption + fundamental project/product difference + poor fit. **Gold visually verbatim but not contiguous in layout-extracted chunk: strict retrieval credit and extractive EM impossible for this item; generator EM possible. Disclosed.**
- Q92 repetition removed from answer; full "Software systems can quickly become extremely complex and difficult to understand." gold span "extremely complex" (short span — read full_answer F1 too).
- Q140 grammar fixed: "What do sunk-cost errors forget about current actions?" gold "cannot influence past events", full adds future-consequences clause.

Q175: answer correct, `source_slides=[17,18,19]` (Cost Leadership /
Differentiation / Focus, one per slide). Retrieval credit any of 17–19.
Readers still get dense top-1 single-slide context, so full-list EM from
context alone is impossible unless the model supplies the other strategies
from prior knowledge. Disclosed.

Unsupported corrections: **none in substance.** Wording variants vs slide text
are flagged above (Q4 when/until, Q55 nearly/near, Q58 pronoun, Q59
engineering approaches/such approaches, Q82 vision questions, Q147
dataset/data set, Q148 paraphrase).

## Rerun design (same as v1 except retrieval credit + QA)
Each deck separate corpus, same slide ranges/chunking/embedder/BM25/RRF,
dense top-1 chunk to readers, deepset ONNX extractive span ≤30 tokens,
SmolLM2 Q4_K_M GGUF VM CPU greedy verbatim prompt, no-RAG same prompt family,
max_tokens=32, threads=4. Runner: `run_pilot_v2.py` (checkpointed generation).
Latency medians in v2 are NOT comparable to v1: other lanes were running heavy
CPU jobs on the same VM during the rerun. Do not report v2 latencies.
Generator reuse/thread disclosure is in the results section below.

## Results: old (v1) vs new (v2), combined n=175
| Metric (combined, n=175) | v1 old | v2 new |
|---|---|---|
| Dense R@1/R@3/R@5 | 74.3 / 88.0 / 95.4 (source-slide def.) | **65.7 / 76.6 / 83.4 strict**; 75.2/87.6/95.4 strict answerable-only (n=153); 74.9/88.0/95.4 source-slide |
| BM25 R@1/R@3/R@5 | 73.1 / 92.6 / 97.1 | **64.6 / 80.6 / 84.6 strict**; 73.9/92.2/96.7 answerable-only; 73.1/92.0/97.1 source-slide |
| Hybrid R@1/R@3/R@5 | 81.7 / 97.7 / 98.9 | **70.9 / 85.1 / 86.3 strict**; 81.0/97.4/98.7 answerable-only; 82.3/97.7/98.9 source-slide |
| Extractive EM / F1 (vs gold_answer) | 28.6% / 0.5208 | **32.6% / 0.5364** (vs full_answer: 29.7% / 0.5198) |
| Q4 generator EM / F1 | 7.4% / 0.2486 | **8.0% / 0.2539** (vs full_answer: 6.3% / 0.2455) |
| No-RAG EM / F1 | 1.1% / 0.0966 | **2.3% / 0.1006** (vs full_answer: 1.1% / 0.0966) |
| F1>=0.5 ext / Q4 / no-RAG | 53.7 / 22.9 / 4.6% | 54.3 / 23.4 / 5.7% |

Per course (hybrid R@1 strict [source-slide]; extractive EM/F1; Q4 EM/F1; no-RAG EM/F1):
- OS n=50: v1 74.0, 24.0/0.5107, 12.0/0.3365, 2.0/0.1256 -> v2 **62.0 [74.0]**, 26.0/0.5264, 14.0/0.3548, 6.0/0.1622. Strict-answerable n=43, hybrid R@1 72.1.
- SE n=50: v1 88.0, 22.0/0.4832, 6.0/0.2244, 0.0/0.1073 -> v2 **64.0 [88.0]**, 22.0/0.4904, 6.0/0.2300, 0.0/0.1066. Answerable n=37, hybrid R@1 86.5. (SE strict drop is almost entirely the 13 impossible list/interleaved golds.)
- Mgmt n=50: v1 78.0, 34.0/0.5557, 4.0/0.1559, 2.0/0.0721 -> v2 **78.0 [80.0]**, 46.0/0.5874, 4.0/0.1502, 2.0/0.0500. Answerable n=49, hybrid R@1 79.6.
- Ent n=25: v1 92.0, 40.0/0.5462, 8.0/0.3070, 0.0/0.0662 -> v2 **88.0 [92.0]**, 40.0/0.5462, 8.0/0.3070, 0.0/0.0662 (reader numbers unchanged; Q152/Q175 prompts+golds unchanged, Q161 impossible gold accounts for strict gap). Answerable n=24, hybrid R@1 91.7.

Honest reading:
- The strict retrieval drop vs v1 is a **definition change + 22 impossible
  golds**, not a retrieval regression: source-slide retrieval is stable/slightly
  up (hybrid R@1 81.7 -> 82.3, from question rewrites Q20/Q23/Q128/Q140/Q54/Q71)
  and strict answerable-only hybrid R@1 is 81.0.
- Extractive EM gain (+4.0 pts) is partly gold-span alignment: expanded Mgmt
  golds (Q125/Q138/Q141/Q142/Q147) now match the spans the extractor returns
  (Mgmt EM 34 -> 46). Against full_answer, combined extractive EM is 29.7%
  (+1.1 vs v1) and F1 0.5198 (flat). Report both.
- Q4/no-RAG gains are small and item-driven (e.g. Q20 now answered "heap",
  EM both with and without RAG). Rewritten Q54/Q128 hurt the generator
  ("Customer-related problem", "Yes") despite hybrid source-slide hits.
- Generator method disclosure: retrieval + extractive were fully rerun for
  all 175. For the Q4/no-RAG generator, 24 questions were regenerated in v2
  (all 6 changed prompts Q20/Q23/Q54/Q71/Q128/Q140 + 18 unchanged prompts);
  the 18 unchanged-prompt regenerations were byte-identical to v1 (36/36
  Q4+no-RAG predictions, greedy deterministic). The remaining 151 predictions
  were carried over from v1 **only where question and dense top-1 chunk were
  verified identical to v1** (same model/prompt/greedy/max_tokens), labelled
  `gen_source=reused_v1_identical_prompt` per row, because shared VM CPU quota
  made full regeneration ~54 s/question-pair (ETA >2 h). This is not claimed
  as full regeneration. Full regeneration is resumable:
  `GEN_THREADS=1 venv/bin/python run_pilot_v2.py` (no reuse flag) continues
  from `pilot_checkpoint_v2.json` (24 done). Generator thread count was 1 in
  v2 (v1: 4) for the same quota reason; latency medians are not comparable
  to v1 and should not be reported from v2.

