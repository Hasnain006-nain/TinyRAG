# TinyRAG Experiment 2 — Analysis (23 Dec 2026)

Hardware: Colab Tesla T4 GPU, answer quality only. Timings are GPU timings, never CPU latency/memory.
Sample: same seed-42 sample, 500 questions / 447 contexts / 529 chunks (asserted in run).
Reader caveat (mandatory): extractive reader `deepset/minilm-uncased-squad2` is supervised, fine-tuned on SQuAD v2 train; the SmolLM2-1.7B generator is zero-shot. The comparison is therefore not like-for-like in training.

## Verified results (recomputed from per-question CSVs, n=500 each; matches summary.json/csv)

| Condition | EM (%) | Token F1 | EM-max (%) | F1-max | Mean input tokens | McNemar vs minilm_top1 (exact, two-sided) |
|---|---:|---:|---:|---:|---:|---|
| minilm_top1 (baseline, exp.1) | 37.2 | 0.5179 | 44.0 | 0.5734 | — | — |
| minilm_top3 | 39.2 | 0.5268 | 46.2 | 0.5843 | 631.8 | p = 0.268, ns (38 vs 28) |
| minilm_top5 | 34.6 | 0.4819* | 40.2 | 0.5316 | 937.4 | p = 0.171, ns (32 vs 45) |
| hybrid_rrf_top1 | 39.4 | 0.5433 | 45.8 | 0.5971 | 312.4 | p = 0.0266, significant (16 vs 5) |
| extractive_reader | 58.2 | 0.6993 | 70.0 | 0.7653 | 159.4 | p = 4.7e-18 (131 vs 26) |
| extractive_gold | 70.4 | 0.8360 | 83.4 | 0.9022 | 179.0 | p = 4.8e-34 (188 vs 22) |

\* Recomputed Token F1 for minilm_top5 is 0.4835 (summary.csv/json); 0.4819 in the handoff summary does not match the files. File values used throughout. Likewise hybrid F1 0.5433 (not 0.5417), extractive F1 0.6993 (not 0.6629), extractive_gold F1 0.8360 (not 0.7757).

F1 differences vs minilm_top1 (paired bootstrap 95% CI): top3 +0.0090 [−0.021, 0.039]; top5 −0.0343 [−0.067, −0.002]; hybrid +0.0254 [0.007, 0.044]; extractive +0.1814 [0.144, 0.220]; extractive_gold +0.3181 [0.276, 0.359].

Retrieval (closed corpus): hybrid RRF Recall@1 87.8%, Recall@3 95.4%, Recall@5 97.4%, Recall@10 98.8%, MRR 0.921, mean first-gold rank 1.494. MiniLM Recall@1 80.2%, MRR 0.870; BM25 Recall@1 84.2%, MRR 0.896.

Hit/miss splits: extractive reader on MiniLM top-1 hits (n=401) EM 71.6%, F1 0.8471; on misses (n=99) EM 4.0%, F1 0.1007. Hybrid on hybrid hits (n=439) EM 44.2%, F1 0.6020; misses (n=61) EM 4.9%. Top5 with gold in top 5 (n=476) EM 36.1%; outside (n=24) EM 4.2%.

GPU inference time (quality run only, not CPU): generative conditions 0.67–1.44 s/question mean on T4; extractive reader ~0.011 s/question on T4. Do not quote as laptop latency.

## Honest interpretation

1. **Generation is not worth its cost for extractive QA on this benchmark.** A lightweight extractive reader on the same retrieved chunk reaches EM 58.2% / F1 0.6993 vs generative 37.2% / 0.5179 (+21.0 EM points, p = 4.7e-18), and on gold passage 70.4% / 0.8360 vs generative gold 43.8% / 0.5979. Caveat: reader is SQuAD-v2 supervised, generator zero-shot; SQuAD answers are spans by construction, which favours extraction. Claim must stay bounded to extractive-style factual QA.
2. **More context does not help this generator.** Top-3: +2.0 EM points, not significant, at ~2x prompt tokens (631.8 vs ~312). Top-5: −2.6 EM points vs top-1 (ns for EM, F1 significantly lower), at 937.4 mean input tokens — extra passages distract (consistent with lost-in-the-middle / noise literature).
3. **Hybrid fusion is a real, cheap win.** Hybrid RRF top-1 EM 39.4% vs MiniLM 37.2% (+2.2 points, p = 0.0266; F1 CI excludes zero), Recall@1 87.8% vs 80.2%. Small but significant, and robust under scaling (Section 6.5).
4. Reader is the binding constraint, now measured directly: extractive reader on hits 71.6% EM vs generative on hits 45.1%.

## Still pending

CPU profiling: peak process RSS, stage-wise CPU latency (median/p95), quantised generation on CPU. Human hand-coding of 100-failure sample. GitHub repo update.
