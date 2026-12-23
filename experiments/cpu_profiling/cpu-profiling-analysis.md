# TinyRAG CPU profiling — 23 Dec 2026

Hardware: VM, AMD EPYC 9D25 shared vCPUs (4 threads used), 7.8 GB RAM total.
This is NOT the original i7-10610U / 16 GB laptop. All numbers below are
indicative VM-CPU costs, labelled as such wherever used. Seed-42 sample,
529 chunks (1,024 chars, overlap 128), MiniLM top-1.

## Retrieval + extractive reader (n=100, cpu_profiling.py)
- Index embedding, 529 chunks: 25.69 s (run 1) / 26.35 s (run 2), one-time.
- Embed query: median 2.29 ms (run 1) / 2.68 ms (run 2); p95 ~67 ms in both
  runs — tail inflated by shared-VM contention, median is the robust figure.
- Dense retrieve (exact cosine, 529 chunks): median 0.05 ms, p95 0.07–0.08 ms.
- BM25 retrieve: median 1.94 ms (run 1) / 2.20 ms (run 2), p95 3.36–4.03 ms.
- Prompt build: median 0.01 ms.
- Extractive reader (deepset/minilm-uncased-squad2 ONNX, 133.1 MB, load 1.16 s):
  median 82.78 ms, p95 124.46 ms, mean 71.38 ms per question.
  Subset EM 43.0% here uses crude independent start/end argmax span decoding;
  it is NOT comparable with the 58.2% proper sliding-window result (exp. 2).
  Only its latency/memory are used.
- Peak RSS: 822 MB sampled (retrieval only); 934 MB sampled / 891 MB
  ru_maxrss with extractive reader loaded in the same process.

## Quantised generation (n=50, gen_profiling.py)
SmolLM2-1.7B-Instruct GGUF Q4_K_M (official HuggingFaceTB file, 1,055.6 MB),
llama-cpp-python, chat template, greedy, <=32 tokens, 4 threads.
- Load: 1.43 s (file cached; first load 25.74 s incl. page-cache cold read).
- Generate: median 6,555 ms, p95 9,804 ms, mean 6,763 ms per question;
  mean completion 7.0 tokens.
- Subset EM 32.0% (16/50, first-50 subset; small-n, indicative only —
  full-sample FP32 EM is 37.2%).
- Peak RSS 2,249 MB sampled / 2,145 MB ru_maxrss for the whole process
  (embedder stage + GGUF generator in one process).
- Note: an earlier plain-completion prompt produced empty output (EOS first);
  that run is invalid and kept as gen_q4_invalid_plain_prompt.json.

## Comparison (VM CPU)
- Extractive reading is ~79x faster than Q4 generation at the median
  (82.78 ms vs 6,555 ms) and the full extractive pipeline peaks at ~0.93 GB
  RSS vs ~2.25 GB for the Q4 generative pipeline in-process.
- Q4 weights file 1.06 GB vs ~6.8 GB FP32 weights in the original run:
  quantisation cuts weight footprint ~6.4x; Q4 generation median 6.6 s/q on
  this VM vs 10.98 s/q mean FP32 on the original laptop (different hardware,
  not a controlled speed comparison).
- Retrieval stages are negligible next to either reader: embed ~2–3 ms,
  dense search 0.05 ms, BM25 ~2 ms, prompt build 0.01 ms.

## Caveats
Shared VM CPU (contention inflates p95, esp. embed); not the target laptop;
Q4 EM is a 50-question subset; extractive subset EM uses crude decoding and
is not quoted as quality; FP32/BF16 generator peak RSS on CPU still not
measured (FP32 weights alone ~6.8 GB exceed this VM's comfortable RAM);
no Q8_0 official GGUF exists in the HuggingFaceTB repo (Q4_K_M only).
