# TinyRAG corpus-scaling retrieval results (23 Dec 2026, local CPU)

## Setup

- Same 500 seed-42 SQuAD dev-v1.1 questions and 1,024-character chunks
  (128 overlap) as the original TinyRAG run. Gold chunk = chunk of the gold
  passage fully containing the answer span.
- Corpora: **447** original passages; **2,067** = all SQuAD dev contexts;
  **10,000** = dev + seeded SQuAD train contexts; **20,958** = every unique
  SQuAD context (dev + train). 50k/100k passages are not reachable with
  SQuAD-only distractors (SQuAD has 20,958 unique contexts in total), so
  20,958 is the largest same-distribution corpus; going further would mean
  mixing in another source and changing the distractor distribution.
  Larger corpora shuffled (seed 42) so gold passages are not first.
- Methods: MiniLM dense (`all-MiniLM-L6-v2`, ONNX FP32 export of the same
  weights, mean pooling, L2-normalised, 256 word-piece truncation, exact
  cosine search); BM25 Okapi (k1=1.5, b=0.75, audit formula); hybrid
  reciprocal-rank fusion of the two (k=60).
- **Hardware: this VM's CPU (AMD EPYC 9D25, shared vCPUs), NOT the original
  i7-10610U laptop.** Latency/indexing times are indicative only and must
  not be quoted as laptop numbers. Dense indexing time is the measured
  chunk-encoding time summed over the corpus chunks (batched, length-sorted).
  Index size excludes chunk text storage (common to all methods); dense =
  float32 matrix, BM25 = pickled postings/idf/doc-lengths.

## Reproduction check (447 passages, 529 chunks)

MiniLM Recall@1 **80.2%**, Recall@5 95.2%, Recall@10 97.2% — exact match
with the paper (MRR 0.870 vs paper 0.868, ONNX-vs-PyTorch rounding).
BM25 Recall@1 **84.2%**, Recall@5 95.6%, Recall@10 97.4%, MRR 0.896 —
exact match with the 23 Dec audit computation.

## Paper-ready table

| Corpus (passages / chunks) | Method | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Index (MB) | Indexing (s) | Query (ms) |
|---|---|---|---|---|---|---|---|---|
| 447 / 529 | MiniLM | 80.2 | 95.2 | 97.2 | 0.870 | 0.8 | 13.8 | 7.3 |
| 447 / 529 | BM25 | 84.2 | 95.6 | 97.4 | 0.896 | 0.5 | 0.03 | 0.7 |
| 447 / 529 | Hybrid RRF | **87.8** | **97.4** | **98.8** | **0.921** | 1.4 | 13.8 | 8.1 |
| 2,067 / 2,435 | MiniLM | 64.2 | 87.0 | 92.0 | 0.742 | 3.7 | 63.3 | 7.9 |
| 2,067 / 2,435 | BM25 | **76.4** | 93.2 | 94.0 | **0.840** | 1.9 | 0.15 | 3.3 |
| 2,067 / 2,435 | Hybrid RRF | 75.2 | **94.0** | **95.8** | 0.833 | 5.6 | 63.5 | 11.6 |
| 10,000 / 11,578 | MiniLM | 57.8 | 84.4 | 88.8 | 0.692 | 17.8 | 294.5 | 11.2 |
| 10,000 / 11,578 | BM25 | **73.2** | 89.4 | 91.8 | **0.807** | 7.5 | 1.06 | 18.0 |
| 10,000 / 11,578 | Hybrid RRF | 72.2 | **90.8** | **93.8** | 0.805 | 25.3 | 295.5 | 31.2 |
| 20,958 / 24,251 | MiniLM | 55.6 | 81.4 | 87.6 | 0.667 | 37.3 | 614.4 | 15.8 |
| 20,958 / 24,251 | BM25 | 70.0 | **88.4** | 91.2 | 0.785 | 14.7 | 2.05 | 40.3 |
| 20,958 / 24,251 | Hybrid RRF | **70.6** | 87.8 | **93.0** | **0.788** | 51.9 | 616.4 | 60.8 |

Query ms = mean per question including question encoding for dense/hybrid
(batch-1 encode 7.1 ms on this VM), search only for BM25. Full numbers in
`scaling_results.csv` / `scaling_results.json`.

## Interpretation

1. **The 447-passage corpus is easy, and dense retrieval degrades fastest.**
   Growing the corpus 47x (447 -> 20,958 passages) drops MiniLM Recall@1
   from 80.2% to 55.6% (-24.6 points); BM25 drops 84.2% -> 70.0% (-14.2).
   The original headline retrieval numbers therefore overstate what the
   same system would do on a realistic course-sized collection.
2. **BM25 beats MiniLM at every scale, and the gap widens with scale**
   (Recall@1 gap: +4.0, +12.2, +15.4, +14.4 points). On this benchmark the
   dense embedder is never the best single retriever. Caveat: SQuAD
   questions share vocabulary with their passages, which favours lexical
   matching; this ordering may not transfer to paraphrased student
   questions over course material.
3. **Hybrid RRF is the robust choice**: best or near-best Recall@5/@10 at
   every scale, best Recall@1 at 447 and 20,958, and it collapses the
   catastrophic tail (mean gold rank 6.8 at 20,958 vs 53.2 MiniLM /
   52.4 BM25). If the generator is ever fed top-3/top-5, hybrid is the
   retriever to feed it from.
4. **Retrieval cost is negligible next to generation at every scale.**
   Even at 20,958 passages the slowest query path (hybrid, 60.8 ms) is
   ~0.6% of the 10.98 s/question generation time. Index size stays small
   (<=52 MB hybrid at 24k chunks). The real dense cost is one-time
   indexing: ~10 min to embed 24k chunks on this VM vs 2 s for BM25 —
   acceptable offline, but worth stating.
5. **Implication for the paper**: the component-choice question sharpens.
   Not only may the generator add little over an extractive reader, the
   dense retriever itself adds nothing over BM25 alone on this benchmark
   and loses more as the corpus grows; the defensible design is BM25 or
   hybrid retrieval, with dense-only as the cautionary baseline. Any
   claim that dense retrieval helps needs a paraphrase-heavy or
   course-material test where lexical overlap is weaker.

## Caveats

- Distractors are same-distribution SQuAD passages (Wikipedia); a real
  course corpus differs in style and redundancy.
- Exact search, no ANN index; latency will differ with FAISS/HNSW but
  recall would be essentially unchanged at this scale.
- Timings from a shared VM CPU, not the i7 laptop; re-profile on the
  laptop before quoting latency in the paper.
- One seed, 500 questions; Recall@1 differences of ~1 point between BM25
  and hybrid at large scale are within noise (no paired test run here).
