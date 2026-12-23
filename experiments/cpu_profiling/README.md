# CPU profiling

Stage-wise latency and peak-memory measurements. Two machines, always
labelled — do not mix them:

- **VM CPU** (shared AMD EPYC vCPUs, 4 threads, 7.8 GB RAM): retrieval
  stages, extractive reader, SmolLM2 Q4_K_M generation. Full analysis in
  [`cpu-profiling-analysis.md`](cpu-profiling-analysis.md).
- **i7 laptop** (original TinyRAG machine, Windows, 4 threads, n=50):
  extractive reader only, in [`results_i7.json`](results_i7.json).

## Headline numbers

| Stage | Hardware | Median | Peak RSS |
|---|---|---:|---:|
| Embed query | VM CPU (n=100) | 2.29–2.68 ms (p95 ~67 ms, shared-VM contention) | — |
| Dense retrieve, 529 chunks | VM CPU | 0.05 ms | — |
| BM25 retrieve | VM CPU | 1.94–2.20 ms | — |
| Extractive reader | VM CPU (n=100) | 82.78 ms | ~0.93 GB full pipeline |
| SmolLM2 Q4_K_M generation | VM CPU (n=50) | 6,555 ms | ~2.25 GB in-process |
| Extractive reader only | i7 laptop (n=50) | **133.62 ms** (p95 222.01 ms) | **949.6 MB** |
| Extractive end-to-end | i7 laptop (n=50) | 142.14 ms (p95 236.06 ms) | (same process) |

## Caveats (also in the analysis file)

- Shared-VM contention inflates p95, especially query embedding; medians
  are the robust figures.
- Extractive subset EM in the profiling scripts uses crude span decoding
  and is a sanity check only — quality figures are the sliding-window
  results in the paper (58.2% SQuAD / 64.2% SciQ). Q4 subset EM (32.0%,
  n=50) is indicative only.
- FP32 generation peak RSS on the i7 laptop is **not measured** (torch DLL
  blocked by Windows Application Control policy); Q4 generation on the i7
  is also not measured (llama-cpp build failed there). Q4 numbers above are
  VM-CPU labelled.
- `gen_q4_invalid_plain_prompt.json` is kept for transparency: an earlier
  plain-completion prompt produced empty output and that run is invalid.
- The GGUF model file is not redistributed; `gen_profiling.py` expects the
  official HuggingFaceTB SmolLM2 Q4_K_M file locally.
