# Experiment 3 — results summary

**Hardware: Colab T4 GPU. Answer-quality evidence only** — no CPU latency
or memory conclusion is drawn from this experiment. Design, sampling,
pinned revisions, statistics and reproduction notes are in
[`README-experiment3-lane1-lane2.md`](README-experiment3-lane1-lane2.md);
the run script is `tinyrag_experiment3_lane1_lane2.py`.

Two replication arms answering the two main threats to the SQuAD result:
(Lane 1) a second dataset, SciQ, where the extractive reader was not
fine-tuned; (Lane 2) a second generator, Qwen2.5-1.5B-Instruct, on the
identical SQuAD seed-42 sample.

## SciQ (500 sampled validation questions; 500 unique supports, 561 chunks)

Retrieval Recall@1: BM25 **94.0%**, hybrid RRF 90.8%, MiniLM 84.8%.

| Condition (n=500 each) | Exact Match | Token F1 |
|---|---:|---:|
| SmolLM2-1.7B, MiniLM top-1 | **49.0%** | 0.6331 |
| Extractive reader, same MiniLM top-1 chunk | **64.2%** | 0.7529 |
| SmolLM2, gold support | 53.2% | 0.6791 |
| SmolLM2, no retrieval | 20.4% | 0.2981 |

Extractive vs generative on identical evidence: Holm-adjusted
p = 1.8 × 10⁻⁹ (paper, Section 6.7). Caveats: the reader's backbone
pretraining exposure to SciQ text cannot be ruled out, and gold answers
are verbatim spans in the support for 462/500 sampled questions (92.4%),
so SciQ remains an extractive-friendly benchmark.

## Qwen2.5-1.5B-Instruct on SQuAD (identical sample, prompt, greedy, FP32)

| Condition (n=500 each) | Exact Match | Token F1 |
|---|---:|---:|
| Qwen, MiniLM top-1 | **51.4%** | 0.6308 |
| Qwen, gold passage | 62.8% | 0.7538 |
| SmolLM2, MiniLM top-1 (experiment 1, for reference) | 37.2% | 0.5179 |

The first run's per-question outputs were lost with its Colab session, so
the identical notebook was rerun unchanged with outputs written to Drive;
every headline score reproduced exactly. The Qwen-vs-SmolLM2 comparison is
therefore **paired** on the same 500 questions: top-1 +14.2 Exact Match
points (bootstrap 95% CI 10.2 to 18.2; 94 vs. 23 discordant; exact
McNemar Holm-adjusted p = 6.7 × 10⁻¹¹; Token F1 difference +0.113, 95% CI
0.078 to 0.148), and with gold passage +19.0 points (95% CI 14.8 to 23.4;
118 vs. 23 discordant; Holm-adjusted p = 6.9 × 10⁻¹⁶; F1 difference
+0.156, 95% CI 0.119 to 0.193). Holm correction spans the six primary
contrasts of this run. Each generator used its native chat template, so
template differences are part of the measured contrast.

Token F1 bootstrap 95% CIs (10,000 resamples, seed 42): SciQ SmolLM2
top-1 0.6331 [0.597, 0.668]; SciQ extractive 0.7529 [0.719, 0.786];
SciQ gold support 0.6791 [0.644, 0.713]; SciQ no retrieval 0.2981
[0.263, 0.334]; SQuAD Qwen top-1 0.6308 [0.592, 0.668]; SQuAD Qwen gold
0.7538 [0.721, 0.786].

Raw notebook logs are not included in this repository; the numbers above
are from `summary.json` in this folder (the rerun's final summary),
cross-checked against the per-question CSVs and `paper/paper-final.md`
Section 6.7 and the abstract.
