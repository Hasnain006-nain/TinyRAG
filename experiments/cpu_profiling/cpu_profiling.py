"""TinyRAG CPU profiling (local VM CPU only, NOT the i7-10610U laptop).

Stages per question (seed-42 sample, first N=100): embed query (MiniLM ONNX
FP32), retrieve (exact cosine over 529 chunks; BM25 too), prompt build,
extractive reader (deepset/minilm-uncased-squad2, torch CPU), and optionally
quantised generation (GGUF via llama-cpp, separate process recommended).
Peak RSS: psutil sampling thread + ru_maxrss. Median/p95 latency per stage.
"""
import argparse, json, math, os, re, resource, threading, time
from collections import Counter
import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
SCALING = os.path.join(HERE, "..", "scaling-2026-12-23")
TOK_RE = re.compile(r"[a-z0-9]+")
CHUNK, OVERLAP = 1024, 128
PROMPT = ("Answer the question using only the context. "
          "Give the shortest answer phrase.\n\nContext: {ctx}\n\nQuestion: {q}\nAnswer:")


def chunk_text(text):
    out, start = [], 0
    while start < len(text):
        end = min(start + CHUNK, len(text))
        out.append(text[start:end])
        if end >= len(text):
            break
        start = end - OVERLAP
    return out


def load_sample(n):
    import random
    data = json.load(open(f"{SCALING}/data/dev-v1.1.json"))["data"]
    rows, seen, contexts = [], set(), []
    for art in data:
        for p in art["paragraphs"]:
            key = (art["title"], p["context"])
            if key not in seen:
                seen.add(key); contexts.append(key)
            for qa in p["qas"]:
                rows.append(dict(id=qa["id"], title=art["title"],
                                 question=qa["question"], context=p["context"],
                                 answer=qa["answers"][0]["text"]))
    # exact seed-42 sample ids saved by diagnostic run
    import csv
    ids = []
    with open(os.path.join(HERE, "..", "colab-results-2026-12-23",
                           "sample_ids.csv")) as f:
        for row in csv.DictReader(f):
            ids.append(row["question_id"])
    by_id = {r["id"]: r for r in rows}
    sample = [by_id[i] for i in ids]
    gold = {(r["title"], r["context"]) for r in sample}
    assert len(sample) == 500 and len(gold) == 447, (len(sample), len(gold))
    # preserve gold-doc order of first appearance (original corpus order approx)
    gold_docs, seen2 = [], set()
    for r in sample:
        k = (r["title"], r["context"])
        if k not in seen2:
            seen2.add(k); gold_docs.append(k)
    chunks = []
    for title, ctx in gold_docs:
        for c in chunk_text(ctx):
            chunks.append(c)
    return sample[:n], chunks


class RSSSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0; self.stop_flag = False
        self.proc = psutil.Process()
    def run(self):
        while not self.stop_flag:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.02)


def stats(xs):
    xs = sorted(xs)
    return dict(n=len(xs), median_ms=round(1000*np.median(xs), 2),
                p95_ms=round(1000*xs[min(len(xs)-1, int(0.95*len(xs)))], 2),
                mean_ms=round(1000*np.mean(xs), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-extractive", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    sampler = RSSSampler(); sampler.start()
    t0 = time.time()
    sample, chunks = load_sample(args.n)
    print(f"sample={len(sample)} chunks={len(chunks)}", flush=True)

    # --- embedder (MiniLM ONNX FP32, same weights as scaling) ---
    import onnxruntime as ort
    from tokenizers import Tokenizer
    so = ort.SessionOptions(); so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(f"{SCALING}/model/model.onnx", so,
                                providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(f"{SCALING}/model/tokenizer.json")
    tok.enable_truncation(max_length=256)
    tok.enable_padding()

    def embed(texts):
        if len(texts) > 32:
            return np.vstack([embed(texts[i:i + 32])
                              for i in range(0, len(texts), 32)])
        encs = tok.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        types = np.array([e.type_ids for e in encs], dtype=np.int64)
        feed = {i.name: v for i, v in zip(sess.get_inputs(), [ids, mask, types])}
        out = sess.run(None, feed)[0]
        m = mask[:, :, None].astype(np.float32)
        emb = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    t = time.time(); chunk_emb = embed(chunks); index_s = time.time() - t
    print(f"index embed {len(chunks)} chunks in {index_s:.1f}s", flush=True)

    # BM25 structures
    docs_tok = [TOK_RE.findall(c.lower()) for c in chunks]
    df = Counter()
    for d in docs_tok:
        df.update(set(d))
    avgdl = np.mean([len(d) for d in docs_tok]); N = len(chunks)
    idf = {w: math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) for w in df}
    tfs = [Counter(d) for d in docs_tok]

    def bm25_top1(q):
        scores = np.zeros(N)
        for w in TOK_RE.findall(q.lower()):
            if w not in idf: continue
            for i, tf in enumerate(tfs):
                f = tf.get(w, 0)
                if f:
                    scores[i] += idf[w] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * len(docs_tok[i]) / avgdl))
        return int(np.argmax(scores))

    # warmup
    embed([sample[0]["question"]])
    stages = {k: [] for k in ["embed_query", "retrieve_dense", "retrieve_bm25",
                              "prompt_build"]}
    top1_chunks = []
    for r in sample:
        t = time.perf_counter(); q = embed([r["question"]])[0]
        stages["embed_query"].append(time.perf_counter() - t)
        t = time.perf_counter(); top = int(np.argmax(chunk_emb @ q))
        stages["retrieve_dense"].append(time.perf_counter() - t)
        t = time.perf_counter(); bm25_top1(r["question"])
        stages["retrieve_bm25"].append(time.perf_counter() - t)
        t = time.perf_counter()
        _ = PROMPT.format(ctx=chunks[top], q=r["question"])
        stages["prompt_build"].append(time.perf_counter() - t)
        top1_chunks.append(chunks[top])

    result = dict(hardware="VM: AMD EPYC 9D25 shared vCPUs (4), 7.8GB RAM total; NOT i7-10610U laptop",
                  threads=args.threads, n_questions=len(sample),
                  n_chunks=len(chunks), index_embed_s=round(index_s, 2),
                  stages={k: stats(v) for k, v in stages.items()})

    if not args.skip_extractive:
        # deepset/minilm-uncased-squad2 via ONNX export (lquint/...-onnx)
        t = time.time()
        eso = ort.SessionOptions(); eso.intra_op_num_threads = args.threads
        esess = ort.InferenceSession(f"{HERE}/models/extractive/model.onnx",
                                     eso, providers=["CPUExecutionProvider"])
        etok = Tokenizer.from_file(f"{HERE}/models/extractive/tokenizer.json")
        etok.enable_truncation(max_length=512, strategy="only_second")
        result["extractive_load_s"] = round(time.time() - t, 2)
        result["extractive_onnx_mb"] = round(
            os.path.getsize(f"{HERE}/models/extractive/model.onnx") / 1e6, 1)
        lat, exact = [], 0
        for r, ctx in zip(sample, top1_chunks):
            t = time.perf_counter()
            enc = etok.encode(r["question"], ctx)
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            types = np.array([enc.type_ids], dtype=np.int64)
            feed = {i.name: v for i, v in
                    zip(esess.get_inputs(), [ids, mask, types])}
            start_logits, end_logits = esess.run(None, feed)[:2]
            s = int(np.argmax(start_logits)); e = int(np.argmax(end_logits))
            if e < s: e = s
            ans = etok.decode(enc.ids[s:e + 1])
            lat.append(time.perf_counter() - t)
            exact += ans.strip().lower() == r["answer"].strip().lower()
        result["extractive_reader"] = stats(lat)
        result["extractive_em_subset_pct"] = round(100 * exact / len(sample), 1)

    sampler.stop_flag = True; sampler.join()
    result["peak_rss_mb_sampled"] = round(sampler.peak / 1e6, 1)
    result["peak_rss_mb_ru_maxrss"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    result["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(result, indent=2))
    json.dump(result, open(f"{HERE}/cpu_profiling_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
