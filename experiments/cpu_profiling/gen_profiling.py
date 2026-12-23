"""Quantised generator CPU profiling, one GGUF per process (clean peak RSS).
Same seed-42 sample, MiniLM top-1 chunk (recomputed), verbatim-ish prompt,
greedy, <=32 tokens. VM CPU only, NOT i7 laptop."""
import argparse, json, os, resource, threading, time
import numpy as np, psutil
from cpu_profiling import load_sample, stats, RSSSampler, PROMPT, SCALING

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()

sampler = RSSSampler(); sampler.start()
sample, chunks = load_sample(args.n)

# top-1 chunks via MiniLM ONNX (same as cpu_profiling)
import onnxruntime as ort
from tokenizers import Tokenizer
so = ort.SessionOptions(); so.intra_op_num_threads = args.threads
sess = ort.InferenceSession(f"{SCALING}/model/model.onnx", so,
                            providers=["CPUExecutionProvider"])
tok = Tokenizer.from_file(f"{SCALING}/model/tokenizer.json")
tok.enable_truncation(max_length=256); tok.enable_padding()
def embed(texts):
    if len(texts) > 32:
        return np.vstack([embed(texts[i:i+32]) for i in range(0, len(texts), 32)])
    encs = tok.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    types = np.array([e.type_ids for e in encs], dtype=np.int64)
    feed = {i.name: v for i, v in zip(sess.get_inputs(), [ids, mask, types])}
    out = sess.run(None, feed)[0]
    m = mask[:, :, None].astype(np.float32)
    emb = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)
chunk_emb = embed(chunks)
top1 = [chunks[int(np.argmax(chunk_emb @ embed([r["question"]])[0]))]
        for r in sample]
del sess, chunk_emb

from llama_cpp import Llama
t = time.time()
llm = Llama(model_path=args.gguf, n_ctx=1024, n_threads=args.threads,
            verbose=False)
load_s = time.time() - t
lat, exact, ntok = [], 0, []
for r, ctx in zip(sample, top1):
    prompt = PROMPT.format(ctx=ctx, q=r["question"])
    t = time.perf_counter()
    out = llm.create_chat_completion(messages=[{"role":"user","content":prompt}], max_tokens=32, temperature=0.0)
    lat.append(time.perf_counter() - t)
    ans = out["choices"][0]["message"]["content"].strip().split("\n")[0].strip()
    ntok.append(out["usage"]["completion_tokens"])
    exact += ans.lower() == r["answer"].strip().lower()
sampler.stop_flag = True; sampler.join()
res = dict(gguf=os.path.basename(args.gguf),
           gguf_mb=round(os.path.getsize(args.gguf) / 1e6, 1),
           hardware="VM AMD EPYC 9D25 shared vCPUs x4; NOT i7-10610U laptop",
           n=len(sample), threads=args.threads, load_s=round(load_s, 2),
           generate=stats(lat), mean_completion_tokens=round(float(np.mean(ntok)), 1),
           em_subset_pct=round(100 * exact / len(sample), 1),
           peak_rss_mb_sampled=round(sampler.peak / 1e6, 1),
           peak_rss_mb_ru_maxrss=round(
               resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
print(json.dumps(res, indent=2))
name = os.path.basename(args.gguf).replace(".gguf", "")
json.dump(res, open(f"gen_{name}.json", "w"), indent=2)
