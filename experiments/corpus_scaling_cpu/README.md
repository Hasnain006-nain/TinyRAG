# Corpus-scaling retrieval experiment (local VM CPU)

How retrieval quality degrades as the closed 447-passage corpus grows to a
realistic collection size, run 23 Dec 2026. Same 500 seed-42 questions and
1,024-character chunks (128 overlap) as the original run; distractors are
seeded SQuAD train/dev contexts, so the largest corpus is all 20,958
unique SQuAD contexts.

| Corpus (passages) | MiniLM R@1 | BM25 R@1 | Hybrid RRF R@1 |
|---:|---:|---:|---:|
| 447 | 80.2% | 84.2% | **87.8%** |
| 2,067 | 64.2% | **76.4%** | 75.2% |
| 10,000 | 57.8% | 73.2% | 72.2% |
| 20,958 | 55.6% | 70.0% | **70.6%** |

Dense retrieval degrades fastest (-24.6 points over a 47x larger corpus);
BM25 is more robust on this lexically-overlapping benchmark, and the
hybrid is best or near-best at every scale, especially in the tail
(Recall@10). Caveat: SQuAD questions share wording with their passages,
which favours BM25; paraphrased student questions may behave differently.

> **Hardware labelling:** timings were measured on a **cloud VM CPU
> (AMD EPYC 9D25, shared vCPUs)**, *not* the original i7-10610U laptop.
> Indexing/query times are indicative only and must not be quoted as
> laptop numbers. Retrieval quality (Recall/MRR) is hardware-independent.

## Files

- `scaling_experiment.py` — rerunnable scaling experiment (exact search,
  no ANN; MiniLM via ONNX FP32 export of the same weights).
- `scaling_results.csv`, `scaling_results.json` — Recall@1/5/10, MRR,
  index size, indexing time and query latency per corpus/method.
- `scaling-analysis.md` — setup, reproduction check and interpretation.
