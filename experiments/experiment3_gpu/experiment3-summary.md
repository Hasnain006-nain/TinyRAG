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

The Qwen-vs-SmolLM2 headline difference is **unpaired** (per-question CSV
download from that run is pending), so no paired significance is claimed
for it in the paper. Each generator used its native chat template.

Raw notebook logs are not included in this repository; the numbers above
are the run's final summary output, cross-checked against
`paper/paper-final.md` Sections 6.7 and the abstract.
