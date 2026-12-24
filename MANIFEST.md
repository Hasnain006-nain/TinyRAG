# MANIFEST — TinyRAG GitHub update package

> **2026-12-25: manuscript removed from the repository at the author's
> instruction.** The whole remote `paper/` folder was deleted from
> `main` and the manuscript must NOT be re-staged or re-pushed here.
> The master manuscript lives outside this staging folder. This
> staging folder intentionally contains no `paper/` directory.
> Historical mentions below are records of earlier staging rounds only.


Prepared 2026-12-23 (Asia/Kuala_Lumpur) on Muse's own PC. Nothing was pushed.
Staging folder mirrors the repository layout of `Hasnain006-nain/TinyRAG`;
each staged file's destination repo path is its path relative to this folder.
This package is the *update* on top of the already-pushed December text update
(commit fb8587c: README, diagnostic_gpu, experiment2_gpu, corpus_scaling_cpu,
figure .drawio sources, paper/). Files already in the repo and unchanged are
not re-staged, except README.md and paper/paper-final.md, which replace the
pushed versions, and experiments/diagnostic_gpu/, which gains two new files.

## Paper copy timestamp — refresh warning

`paper/paper-final.md` was copied LAST, at 2026-12-23 21:45:05 +08
(13:45:05 UTC). The source file changed during staging (104,495 → 106,781
bytes; source mtime 13:44:51 UTC), consistent with the parallel
foundational-references lane writing to it. The staged copy is byte-identical
to the source as of that moment. **If the references lane writes again after
21:45 +08, re-copy `paper-final.md` before pushing.**

## Staged text files (45 including this MANIFEST.md)

| Destination repo path | Size (bytes) |
|---|---:|
| `README.md` | 10,204 |
| `experiments/course_pilot/README.md` | 3,040 |
| `experiments/course_pilot/course_qa_50.json` | 12,945 |
| `experiments/course_pilot/course_qa_ent.json` | 6,293 |
| `experiments/course_pilot/course_qa_mgmt.json` | 12,383 |
| `experiments/course_pilot/course_qa_se_50.json` | 12,802 |
| `experiments/course_pilot/pilot_combined_summary.json` | 4,184 |
| `experiments/course_pilot/pilot_per_question.csv` | 17,469 |
| `experiments/course_pilot/pilot_per_question_ent.csv` | 8,642 |
| `experiments/course_pilot/pilot_per_question_mgmt.csv` | 16,053 |
| `experiments/course_pilot/pilot_per_question_se.csv` | 17,258 |
| `experiments/course_pilot/pilot_summary.json` | 798 |
| `experiments/course_pilot/pilot_summary_ent.json` | 755 |
| `experiments/course_pilot/pilot_summary_mgmt.json` | 746 |
| `experiments/course_pilot/pilot_summary_se.json` | 732 |
| `experiments/course_pilot/qa_authored.py` | 5,954 |
| `experiments/course_pilot/qa_authored_ent.py` | 2,761 |
| `experiments/course_pilot/qa_authored_mgmt.py` | 5,278 |
| `experiments/course_pilot/qa_authored_se.py` | 5,766 |
| `experiments/course_pilot/run_pilot.py` | 11,420 |
| `experiments/course_pilot/run_pilot_ent.py` | 11,320 |
| `experiments/course_pilot/run_pilot_mgmt.py` | 11,327 |
| `experiments/course_pilot/run_pilot_se.py` | 11,457 |
| `experiments/cpu_profiling/README.md` | 1,981 |
| `experiments/cpu_profiling/cpu-profiling-analysis.md` | 3,012 |
| `experiments/cpu_profiling/cpu_profiling.py` | 8,848 |
| `experiments/cpu_profiling/cpu_profiling_results.json` | 943 |
| `experiments/cpu_profiling/cpu_profiling_results_retrieval_only.json` | 737 |
| `experiments/cpu_profiling/gen_profiling.py` | 3,250 |
| `experiments/cpu_profiling/gen_q4_invalid_plain_prompt.json` | 419 |
| `experiments/cpu_profiling/gen_smollm2-1.7b-instruct-q4_k_m.json` | 419 |
| `experiments/cpu_profiling/results_i7.json` | 1,195 |
| `experiments/diagnostic_gpu/second-coding-agreement.json` | 584 |
| `experiments/diagnostic_gpu/second-coding-summary.md` | 1,192 |
| `experiments/experiment3_gpu/README-experiment3-lane1-lane2.md` | 7,142 |
| `experiments/experiment3_gpu/experiment3-summary.md` | 2,072 |
| `experiments/experiment3_gpu/tinyrag_experiment3_lane1_lane2.py` | 66,367 |
| `figures/Figure1_TinyRAG_Architecture_v9.drawio` | 15,365 |
| `figures/Figure2_Evaluation_Design_v5.drawio` | 15,934 |
| `figures/Figure3_Retrieval_Results_v5.drawio` | 1,398 |
| `figures/Figure4_EndToEnd_Results_v5.drawio` | 1,400 |
| `figures/Figure5_Corpus_Scaling_v5.drawio` | 1,452 |
| `figures/make_figures_journal_v9.py` | 28,720 |
| `paper/paper-final.md` | 106,781 |
| `MANIFEST.md` (this file; staging record — do not push, or push only if wanted) | — |

Total staged size excluding MANIFEST.md: **458,798 bytes** across 44 files.

## Figure PNGs — NOT staged, web upload required

PNG binaries cannot go through the text connector, so they are not in this
package. Upload these five files via the GitHub web UI (or a local git push)
to `figures/` in the repo. Source folder:
`hidden_files/figures-2026-12-23/` (goal workspace, local only).

| PNG file | Destination repo path | Size (bytes) |
|---|---|---:|
| `Figure1_TinyRAG_Architecture_v9.png` | `figures/Figure1_TinyRAG_Architecture_v9.png` | 705,159 |
| `Figure2_Evaluation_Design_v5.png` | `figures/Figure2_Evaluation_Design_v5.png` | 555,848 |
| `Figure3_Retrieval_Results_v5.png` | `figures/Figure3_Retrieval_Results_v5.png` | 455,923 |
| `Figure4_EndToEnd_Results_v5.png` | `figures/Figure4_EndToEnd_Results_v5.png` | 517,922 |
| `Figure5_Corpus_Scaling_v5.png` | `figures/Figure5_Corpus_Scaling_v5.png` | 578,612 |

PNG total: 2,813,464 bytes. The matching `.drawio` sources
(Figure 1 v9; Figures 2–5 v5, strengthened) and `make_figures_journal_v9.py`
ARE staged under `figures/`. Older figure versions and `*_pre-strengthen.png`
files are intentionally excluded.

## Copyright / exclusion notes

- Course slide decks and extracted slide text (`slides_*.txt`) are **excluded**.
  Staged course-pilot files contain authored questions, short gold answer spans
  (longest 16 words; some spans are verbatim short phrases from slides, e.g.
  31 of 350 question/gold fields share an 8-word sequence with slide text),
  short reader predictions (longest 193 characters), scripts and summaries.
  No slide is reproduced beyond those short spans, matching the manuscript
  statement. `run_pilot*.py` therefore need locally supplied slide text to re-run.
- Excluded as non-publishable/internal: strict-reviewer reports, justification/
  evidence audits, model-consultation prompts, paper backups/drafts, DOCX/PDF
  builds, raw experiment-3 notebook logs, human-coding blank sample pack.
- Excluded binaries/data: model files (ONNX/GGUF), embeddings, SQuAD train/dev
  JSON, zips (incl. i7 profiling package), figure PNGs (listed above).
- `gen_q4_invalid_plain_prompt.json` is staged deliberately and labelled invalid
  in the CPU-profiling README/analysis, for transparency.
- No credentials, personal files or absolute home paths were found in staged
  scripts (grep check for keys/passwords/home paths: clean).

## Number verification

README key numbers checked against staged `paper/paper-final.md` after copying:
SQuAD EM 37.2, extractive 58.2, SciQ extractive 64.2 vs generative 49.0,
Qwen 51.4, course pilot hybrid Recall@1 81.7 / extractive EM 28.6 / Q4 EM 7.4,
i7 reader median 133.62 ms / peak 949.6 MB — all present in the paper text.
Hardware labels (GPU quality-only / VM CPU / i7 laptop) are stated in the
root README and each experiment README.


## P0 refresh 2026-12-24 (staged locally, NOT pushed)

Paper (`paper/paper-final.md`) refreshed with: course pilot v2 (author-reviewed,
strict retrieval, hybrid strict R@1 70.9 / answerable 81.0 / source-slide 82.3,
extractive EM 32.6, Q4 8.0, no-RAG 2.3); SciQ/SQuAD retrieved-answer
availability split; held-out renamed question-disjoint retrospective
replication (0 common Q IDs, 89/452 shared passages, 101/500 questions);
CPU same-implementation qualification (i7 133.62/142.14 ms was simplified
argmax, VM sliding-window n=500 EM 58.2 median 287.9 ms contended, argmax
EM 50.0); data availability (supplementary excludes datasets/slide text;
SQuAD CC BY-SA, SciQ CC BY-NC 3.0, official sources). Course v2 summary/QA/
changelog/per-question CSVs added under `experiments/course_pilot/`;
`extractive_pred` stripped from all staged course CSVs; no dataset or slide
text included. Root and course READMEs updated to v2 numbers. Nothing pushed.
