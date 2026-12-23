"""TinyRAG corpus-scaling retrieval experiment (local CPU only).

Same 500 seed-42 SQuAD dev questions and 1024/128 chunking as the original
TinyRAG run. Distractor corpora: 447 (original), all-dev contexts, 10k
passages (SQuAD train contexts added, seeded), and all SQuAD contexts
(dev+train, the largest SQuAD-only corpus; SQuAD has ~21k unique contexts
so 50k/100k passages are not reachable without mixing in another source).

Methods: MiniLM dense (all-MiniLM-L6-v2 ONNX FP32, mean pooling, L2 norm,
256 word-piece truncation -- same model/weights as sentence-transformers),
BM25 Okapi k1=1.5 b=0.75 (audit formula), hybrid RRF (k=60).
Gold = chunk(s) of the gold passage fully containing the answer span.
Rank ties broken by corpus order (stable argsort), as in the audit.
Larger corpora are shuffled with seed 42 so gold passages are not first.
Timings are this VM's CPU, NOT the original i7-10610U laptop.
"""
import csv, json, math, os, pickle, re, time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
TOK_RE = re.compile(r"[a-z0-9]+")
CHUNK, OVERLAP = 1024, 128


def chunk_text(text, size=CHUNK, overlap=OVERLAP):
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        out.append((start, end, text[start:end]))
        if end >= len(text):
            break
        start = end - overlap
    return out


def load_contexts(path):
    data = json.load(open(path))["data"]
    rows, seen, contexts = [], set(), []
    for art in data:
        for p in art["paragraphs"]:
            key = (art["title"], p["context"])
            if key not in seen:
                seen.add(key)
                contexts.append(key)
            for qa in p["qas"]:
                rows.append(dict(id=qa["id"], title=art["title"],
                                 question=qa["question"], context=p["context"],
                                 answer=qa["answers"][0]["text"],
                                 answer_start=qa["answers"][0]["answer_start"]))
    return rows, contexts


# ---------- data ----------
dev_rows, dev_contexts = load_contexts(f"{HERE}/data/dev-v1.1.json")
_, train_contexts = load_contexts(f"{HERE}/data/train-v1.1.json")
df = pd.DataFrame(dev_rows)
ev = df.sample(n=500, random_state=42).reset_index(drop=True)
gold_docs = ev[["title", "context"]].drop_duplicates().reset_index(drop=True)
assert len(gold_docs) == 447, len(gold_docs)
gold_keys = list(zip(gold_docs.title, gold_docs.context))
gold_key_set = set(gold_keys)
print(f"dev contexts={len(dev_contexts)} train contexts={len(train_contexts)}",
      flush=True)

dev_set = set(dev_contexts)
train_only = [c for c in train_contexts if c not in dev_set]
rng = np.random.RandomState(42)
train_perm = rng.permutation(len(train_only))
train_shuffled = [train_only[i] for i in train_perm]

corpora = {}
corpora["447_original"] = gold_keys  # original order, exact replication
for name, ctxs in [
    ("all_dev", dev_contexts),
    ("10k", dev_contexts + train_shuffled[:10000 - len(dev_contexts)]),
    ("all_squad", dev_contexts + train_shuffled),
]:
    perm = np.random.RandomState(42).permutation(len(ctxs))
    corpora[name] = [ctxs[i] for i in perm]
    print(name, len(ctxs), "passages", flush=True)

# ---------- chunk the largest corpus once; subsets via passage membership ----------
# Chunk identity: (passage key, start). Embed each unique chunk once.
all_keys = corpora["all_squad"]
chunk_texts, chunk_owner = [], []          # owner = passage key
passage_chunks = {}
for key in all_keys:
    ids = []
    for s, e, t in chunk_text(key[1]):
        ids.append((len(chunk_texts), s, e))
        chunk_texts.append(t)
        chunk_owner.append(key)
    passage_chunks[key] = ids
print(f"largest corpus chunks={len(chunk_texts)}", flush=True)

# gold chunk global ids per question
gold_global = []
for r in ev.itertuples():
    a_end = r.answer_start + len(r.answer)
    gold_global.append([cid for cid, s, e in passage_chunks[(r.title, r.context)]
                        if s <= r.answer_start and e >= a_end])
assert all(gold_global)

# ---------- MiniLM ONNX embedding (encode once, per-chunk time attribution) ----------
tok = Tokenizer.from_file(f"{HERE}/model/tokenizer.json")
tok.no_padding()
tok.enable_truncation(max_length=256)
sess = ort.InferenceSession(f"{HERE}/model/model.onnx",
                            providers=["CPUExecutionProvider"])
print("onnx threads intra/inter:",
      sess.get_session_options().intra_op_num_threads,
      sess.get_session_options().inter_op_num_threads, flush=True)


def encode(texts, batch=64):
    """Returns (embeddings float32 normalized, per-text seconds array)."""
    encs = tok.encode_batch(texts)
    order = np.argsort([len(e.ids) for e in encs])
    emb = np.zeros((len(texts), 384), dtype=np.float32)
    per_text_t = np.zeros(len(texts))
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        batch_encs = [encs[j] for j in idx]
        maxlen = max(len(e.ids) for e in batch_encs)
        ids = np.zeros((len(idx), maxlen), dtype=np.int64)
        mask = np.zeros((len(idx), maxlen), dtype=np.int64)
        types = np.zeros((len(idx), maxlen), dtype=np.int64)
        for r, e in enumerate(batch_encs):
            ids[r, :len(e.ids)] = e.ids
            mask[r, :len(e.ids)] = e.attention_mask
            types[r, :len(e.ids)] = e.type_ids
        t0 = time.perf_counter()
        out = sess.run(None, {"input_ids": ids, "attention_mask": mask,
                              "token_type_ids": types})[0]
        dt = time.perf_counter() - t0
        m = mask[..., None].astype(np.float32)
        pooled = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
        emb[idx] = pooled.astype(np.float32)
        per_text_t[idx] = dt / len(idx)
        if i % (batch * 40) == 0:
            print(f"  encoded {i}/{len(texts)}", flush=True)
    return emb, per_text_t


t0 = time.perf_counter()
chunk_emb, chunk_encode_t = encode(chunk_texts)
print(f"chunk encoding total {time.perf_counter()-t0:.1f}s", flush=True)
q_emb, _ = encode(list(ev.question), batch=64)
# single-question encode latency (batch=1), 100 questions
single_t = []
for q in list(ev.question)[:100]:
    t0 = time.perf_counter(); encode([q], batch=1)
    single_t.append((time.perf_counter() - t0) * 1000)
q_encode_ms = float(np.mean(single_t))
print(f"question encode batch1 mean {q_encode_ms:.2f} ms", flush=True)
np.save(f"{HERE}/chunk_embeddings.npy", chunk_emb)

# ---------- per-corpus evaluation ----------
results = []
for name, keys in corpora.items():
    key_set = set(keys)
    # chunk order = corpus passage order, chunks in passage order
    local_ids = [cid for key in keys for cid, s, e in passage_chunks[key]]
    local_pos = {cid: i for i, cid in enumerate(local_ids)}
    texts = [chunk_texts[c] for c in local_ids]
    N = len(local_ids)
    gold_local = [[local_pos[c] for c in g] for g in gold_global]
    print(f"\n== {name}: {len(keys)} passages, {N} chunks", flush=True)

    # dense scores
    emb = chunk_emb[local_ids]
    dense_scores = q_emb @ emb.T                      # 500 x N
    dense_index_s = float(chunk_encode_t[local_ids].sum())
    dense_index_mb = emb.nbytes / 1e6
    # dense search latency: per-question matvec + argsort
    lat = []
    for i in range(500):
        t0 = time.perf_counter()
        s = emb @ q_emb[i]; np.argsort(-s, kind="stable")
        lat.append((time.perf_counter() - t0) * 1000)
    dense_search_ms = float(np.mean(lat))

    # BM25 index build (timed)
    t0 = time.perf_counter()
    ctoks = [TOK_RE.findall(t.lower()) for t in texts]
    avgdl = float(np.mean([len(t) for t in ctoks]))
    dfreq = Counter()
    for t in ctoks:
        dfreq.update(set(t))
    idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in dfreq.items()}
    postings = defaultdict(list)
    doc_lens = np.array([len(t) for t in ctoks], dtype=np.float64)
    for j, t in enumerate(ctoks):
        for w, f in Counter(t).items():
            postings[w].append((j, f))
    bm25_index_s = time.perf_counter() - t0
    bm25_index_mb = len(pickle.dumps(
        {"idf": idf, "postings": dict(postings), "doc_lens": doc_lens})) / 1e6

    def bm25_scores(question):
        scores = np.zeros(N)
        for w in set(TOK_RE.findall(question.lower())):
            if w not in idf:
                continue
            for j, f in postings[w]:
                scores[j] += idf[w] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * doc_lens[j] / avgdl))
        return scores

    bm25_all = np.zeros((500, N), dtype=np.float32)
    lat = []
    for i, q in enumerate(ev.question):
        t0 = time.perf_counter()
        bm25_all[i] = bm25_scores(q)
        np.argsort(-bm25_all[i], kind="stable")
        lat.append((time.perf_counter() - t0) * 1000)
    bm25_search_ms = float(np.mean(lat))

    def gold_ranks(score_matrix):
        ranks = []
        for i in range(500):
            order = np.argsort(-score_matrix[i], kind="stable")
            pos = np.empty(N, dtype=np.int64)
            pos[order] = np.arange(1, N + 1)
            ranks.append(min(pos[g] for g in gold_local[i]))
        return np.array(ranks, dtype=float)

    def rank_matrix(score_matrix):
        rm = np.empty((500, N), dtype=np.int32)
        for i in range(500):
            order = np.argsort(-score_matrix[i], kind="stable")
            rm[i, order] = np.arange(1, N + 1)
        return rm

    t0 = time.perf_counter()
    rrf_scores = 1.0 / (60 + rank_matrix(dense_scores)) + \
                 1.0 / (60 + rank_matrix(bm25_all))
    rrf_fusion_ms = (time.perf_counter() - t0) / 500 * 1000

    for method, scores, idx_s, idx_mb, search_ms in [
        ("minilm", dense_scores, dense_index_s, dense_index_mb, dense_search_ms),
        ("bm25", bm25_all, bm25_index_s, bm25_index_mb, bm25_search_ms),
        ("hybrid_rrf", rrf_scores, dense_index_s + bm25_index_s,
         dense_index_mb + bm25_index_mb,
         dense_search_ms + bm25_search_ms + rrf_fusion_ms),
    ]:
        ranks = gold_ranks(scores)
        row = dict(corpus=name, n_passages=len(keys), n_chunks=N, method=method,
                   recall_at_1=float((ranks <= 1).mean()),
                   recall_at_5=float((ranks <= 5).mean()),
                   recall_at_10=float((ranks <= 10).mean()),
                   mrr=float((1 / ranks).mean()),
                   mean_gold_rank=float(ranks.mean()),
                   median_gold_rank=float(np.median(ranks)),
                   index_size_mb=round(idx_mb, 2),
                   indexing_time_s=round(idx_s, 2),
                   mean_search_ms=round(search_ms, 3),
                   mean_query_ms_incl_qencode=round(search_ms + q_encode_ms, 3)
                   if method != "bm25" else round(search_ms, 3))
        results.append(row)
        print(row, flush=True)
    del dense_scores, bm25_all, rrf_scores, ctoks, postings

with open(f"{HERE}/scaling_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader(); w.writerows(results)
json.dump({"machine": "VM CPU (AMD EPYC 9D25, shared vCPUs) -- NOT the i7-10610U laptop",
           "question_encode_batch1_ms": q_encode_ms, "results": results},
          open(f"{HERE}/scaling_results.json", "w"), indent=1)
print("DONE")
