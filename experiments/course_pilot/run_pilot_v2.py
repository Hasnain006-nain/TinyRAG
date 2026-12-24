"""Course-material pilot v2 rerun (corrected QA, Hasnain review 24 Dec 2026).
Same design as v1: each deck separate corpus, 1024-char/128-overlap chunks per
slide (1 chunk/slide in all 4 decks), MiniLM ONNX dense, BM25, RRF hybrid,
dense top-1 chunk to readers, deepset ONNX extractive (span<=30 tok),
SmolLM2 Q4_K_M GGUF VM CPU greedy verbatim prompt + no-RAG, max_tokens=32.
CHANGED vs v1: retrieval credit requires a retrieved chunk CONTAINING the
normalized gold_answer (any slide), except labelled multi-slide Q175 where
any of slides 17-19 counts. v1 fallback (any chunk from source slide when
gold not in it) removed. Source-slide retrieval also reported (= v1 def).
Scoring: EM/F1 vs gold_answer (verbatim span) primary; vs full_answer secondary.
Checkpoint: pilot_checkpoint_v2.json updated after each generated question;
rerunning resumes generation from checkpoint (same-run resume only).
Usage: venv/bin/python run_pilot_v2.py [--skip-gen]
"""
import subprocess, re, json, csv, time, math, os, sys, glob
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/workspace/goals/islamic-university-of-madinah-conference-paper/hidden_files")
HF = f"{BASE}/i7-v2-build/hf-clean/hub"
THREADS = 4
SKIP_GEN = "--skip-gen" in sys.argv
REUSE = "--reuse-identical-prompts" in sys.argv  # see changelog: deterministic identical-prompt carry-over, labelled per row

def pdf_slides(path, n):
    d = {}
    for i in range(1, n + 1):
        t = subprocess.check_output(['pdftotext', '-layout', '-f', str(i), '-l', str(i),
                                     os.path.expanduser(path), '-']).decode()
        d[i] = re.sub(r'\s+', ' ', t).strip()
    return d

def txt_slides(fn):
    txt = open(os.path.join(HERE, fn)).read().split("\n\f\n")
    return {i + 1: ' '.join(t.split()) for i, t in enumerate(txt)}

COURSES = [
    ("OS", "course_qa_50_v2.json", lambda: pdf_slides("~/workspace/user/files/Test.pdf", 50),
     list(range(3, 50)), 50),
    ("SE", "course_qa_se_50_v2.json", lambda: pdf_slides("~/workspace/user/files/CCC2143_Chapter_1.pdf", 31),
     list(range(2, 30)), 31),
    ("MGMT", "course_qa_mgmt_v2.json", lambda: txt_slides("slides_mgmt.txt"),
     list(range(2, 46)), 46),
    ("ENT", "course_qa_ent_v2.json", lambda: txt_slides("slides_ent.txt"),
     list(range(2, 20)), 20),
]

def chunk(text):
    out, s = [], 0
    while s < len(text):
        e = min(s + 1024, len(text)); out.append(text[s:e])
        if e >= len(text): break
        s = e - 128
    return out or [""]

def norm(s): return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split())
def norm_ans(s):
    s = re.sub(r'\b(a|an|the)\b', ' ', s.lower()); s = re.sub(r'[^a-z0-9 ]', ' ', s)
    return ' '.join(s.split())
def em_f1(pred, gold):
    p, g = norm_ans(pred), norm_ans(gold); em = int(p == g)
    pt, gt = p.split(), g.split()
    if not pt or not gt: return em, 0.0
    n = sum((Counter(pt) & Counter(gt)).values())
    if n == 0: return em, 0.0
    pr, rc = n / len(pt), n / len(gt); return em, 2 * pr * rc / (pr + rc)

TOK = re.compile(r"[a-z0-9]+")
def bm25_rank(query, docs):
    dtoks = [TOK.findall(d.lower()) for d in docs]
    N = len(docs); avg = sum(len(d) for d in dtoks) / N
    df = Counter()
    for d in dtoks: df.update(set(d))
    scores = []
    for d in dtoks:
        tf = Counter(d); s = 0.0
        for w in TOK.findall(query.lower()):
            if w not in tf: continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * len(d) / avg))
        scores.append(s)
    return np.argsort(-np.array(scores), kind='stable')

# embedder
import onnxruntime as ort
from tokenizers import Tokenizer
emb_model = glob.glob(f"{HF}/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/onnx/model.onnx")[0]
emb_tok = glob.glob(f"{HF}/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/tokenizer.json")[0]
so = ort.SessionOptions(); so.intra_op_num_threads = THREADS
esess = ort.InferenceSession(emb_model, so, providers=["CPUExecutionProvider"])
etok = Tokenizer.from_file(emb_tok); etok.enable_truncation(max_length=256); etok.enable_padding()
def embed(texts):
    encs = etok.encode_batch(texts)
    arr = {"input_ids": [e.ids for e in encs], "attention_mask": [e.attention_mask for e in encs],
           "token_type_ids": [e.type_ids for e in encs]}
    feed = {i.name: np.array(arr[i.name], dtype=np.int64) for i in esess.get_inputs()}
    out = esess.run(None, feed)[0]
    m = feed["attention_mask"][:, :, None].astype(np.float32)
    emb = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)

# extractive
EXT = f"{BASE}/cpu-profiling-2026-12-23/models/extractive"
xsess = ort.InferenceSession(f"{EXT}/model.onnx", so, providers=["CPUExecutionProvider"])
xtok = Tokenizer.from_file(f"{EXT}/tokenizer.json")
cls_id = xtok.token_to_id("[CLS]"); sep_id = xtok.token_to_id("[SEP]")
def extract(q, ctx):
    q_ids = xtok.encode(q, add_special_tokens=False).ids
    c_ids = xtok.encode(ctx, add_special_tokens=False).ids[:512 - len(q_ids) - 3]
    ids = [cls_id] + q_ids + [sep_id] + c_ids + [sep_id]
    types = [0] * (len(q_ids) + 2) + [1] * (len(c_ids) + 1)
    feed = {"input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "token_type_ids": np.array([types], dtype=np.int64)}
    feed = {k: v for k, v in feed.items() if k in {i.name for i in xsess.get_inputs()}}
    sl, el = [x[0] for x in xsess.run(["start_logits", "end_logits"], feed)]
    lo = len(q_ids) + 2; hi = lo + len(c_ids) - 1; best = (-1e18, lo, lo)
    for s in range(lo, hi + 1):
        for e in range(s, min(hi, s + 29) + 1):
            if sl[s] + el[e] > best[0]: best = (sl[s] + el[e], s, e)
    return xtok.decode(ids[best[1]:best[2] + 1]).strip()

all_rows, per_course = [], {}
for course, qa_fn, get_slides, corpus_slides, slides_total in COURSES:
    slides = get_slides()
    units = [(i, slides[i]) for i in corpus_slides]
    chunks = [(i, c) for i, t in units for c in chunk(t)]
    qa = json.load(open(os.path.join(HERE, qa_fn)))
    t0 = time.time(); cemb = embed([c for _, c in chunks]); index_s = time.time() - t0
    print(course, f"slides={len(units)} chunks={len(chunks)} qa={len(qa)} index_s={index_s:.2f}", flush=True)
    rows = []
    for r in qa:
        q = r['question']; qe = embed([q])[0]
        dense = np.argsort(-(cemb @ qe), kind='stable')
        bm = bm25_rank(q, [c for _, c in chunks])
        rrf = np.zeros(len(chunks))
        for rank, j in enumerate(dense): rrf[j] += 1 / (60 + rank + 1)
        for rank, j in enumerate(bm): rrf[j] += 1 / (60 + rank + 1)
        hyb = np.argsort(-rrf, kind='stable')
        if r['global_qid'] == 175:
            relevant = {j for j, (sl, c) in enumerate(chunks) if sl in (17, 18, 19)}
        else:
            relevant = {j for j, (sl, c) in enumerate(chunks) if norm(r['gold_answer']) in norm(c)}
        src = {j for j, (sl, c) in enumerate(chunks) if sl in r['source_slides']}
        def rec(order, k, rel): return int(any(j in rel for j in order[:k]))
        def firstrank(order, rel):
            for rk, j in enumerate(order, 1):
                if j in rel: return rk
            return None
        row = dict(course=course, qid=r['qid'], global_qid=r['global_qid'], question=q,
                   gold=r['gold_answer'], full_answer=r['full_answer'],
                   slide=r['source_slide'], source_slides=str(r['source_slides']),
                   type=r['type'], correction_category=r['correction_category'], old_question=r['old_question'],
                   gold_in_any_chunk=int(bool(relevant)) if r['global_qid'] != 175 else 0,
                   relevant_slides=str(sorted({chunks[j][0] for j in relevant})),
                   dense_top=str([int(chunks[j][0]) for j in dense[:5]]),
                   bm25_top=str([int(chunks[j][0]) for j in bm[:5]]),
                   hybrid_top=str([int(chunks[j][0]) for j in hyb[:5]]),
                   top1_chunk_slide=int(chunks[dense[0]][0]), _top1_chunk=chunks[dense[0]][1])
        for m, order in (("dense", dense), ("bm25", bm), ("hybrid", hyb)):
            for k in (1, 3, 5):
                row[f"{m}_r{k}"] = rec(order, k, relevant)          # strict
                row[f"{m}_src_r{k}"] = rec(order, k, src)           # source-slide (=v1 def)
            row[f"{m}_rank"] = firstrank(order, relevant)
            row[f"{m}_src_rank"] = firstrank(order, src)
        t0 = time.perf_counter(); pred = extract(q, row['_top1_chunk'])
        row['extractive_ms'] = round((time.perf_counter() - t0) * 1000, 1)
        row['extractive_pred'] = pred
        row['extractive_em'], row['extractive_f1'] = em_f1(pred, r['gold_answer'])
        row['extractive_em_full'], row['extractive_f1_full'] = em_f1(pred, r['full_answer'])
        rows.append(row)
    per_course[course] = dict(rows=rows, corpus=dict(
        slides_total=slides_total, corpus_slides=f"{corpus_slides[0]}-{corpus_slides[-1]}",
        n_slide_units=len(units), n_chunks=len(chunks),
        words=sum(len(t.split()) for _, t in units),
        short_slides=[i for i, t in units if len(t.split()) < 10],
        index_embed_s=round(index_s, 2)))
    all_rows += rows
    def agg(rs, key): return round(100 * float(np.mean([x[key] for x in rs])), 1)
    print(course, "strict dense/bm25/hybrid R@1",
          agg(rows, 'dense_r1'), agg(rows, 'bm25_r1'), agg(rows, 'hybrid_r1'),
          "| src-slide R@1", agg(rows, 'dense_src_r1'), agg(rows, 'bm25_src_r1'), agg(rows, 'hybrid_src_r1'),
          "| ext EM", agg(rows, 'extractive_em'),
          "F1", round(float(np.mean([x['extractive_f1'] for x in rows])), 4), flush=True)

# --- Q4 generator ---
PROMPT = ("Answer the question using only the provided context.\n\n"
"Return ONLY the shortest answer phrase that directly answers the question.\n\n"
"Do not explain your answer.\nDo not repeat the question.\n"
"Do not add information that is not supported by the context.\n"
"For a person question, give the person's name.\n"
"For a location question, give the location.\n"
"For a year/date question, give the year/date.\n"
"For a \"what\" question, give the requested fact or phrase.\n\n"
"Context:\n{ctx}\n\nQuestion:\n{q}\n\nAnswer:")
NORAG = ("Answer the question.\n\n"
"Return ONLY the shortest answer phrase that directly answers the question.\n\n"
"Do not explain your answer.\nDo not repeat the question.\n"
"Do not add unnecessary information.\n"
"For a person question, give the person's name.\n"
"For a location question, give the location.\n"
"For a year/date question, give the year/date.\n"
"For a \"what\" question, give the requested fact or phrase.\n\n"
"Question:\n{q}\n\nAnswer:")

CKPT = os.path.join(HERE, "pilot_checkpoint_v2.json")
ckpt = json.load(open(CKPT)) if os.path.exists(CKPT) else {}
if SKIP_GEN:
    print("skip-gen: retrieval+extractive done; checkpoint entries:", len(ckpt))
else:
    from llama_cpp import Llama
    gguf = f"{BASE}/cpu-profiling-2026-12-23/models/gguf/smollm2-1.7b-instruct-q4_k_m.gguf"
    # GEN_THREADS: v1 used 4; v2 rerun VM CPU quota was shared with other lanes
    # and 4 threads thrashed (~40-98 s/question pair). Generator thread count
    # only; model/prompt/greedy/max_tokens unchanged. Latency not comparable.
    gen_threads = int(os.environ.get("GEN_THREADS", "4"))
    t0 = time.time(); llm = Llama(model_path=gguf, n_ctx=1024, n_threads=gen_threads, verbose=False)
    print("gen_threads", gen_threads, flush=True)
    print("llama load s", round(time.time() - t0, 1), flush=True)
    def gen(prompt):
        out = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                         max_tokens=32, temperature=0.0)
        return out["choices"][0]["message"]["content"].strip().split("\n")[0].strip()
    # v1 predictions for identical-prompt reuse (only with --reuse-identical-prompts)
    old_pred = {}
    if REUSE:
        for fn, off in (("pilot_per_question.csv",0),("pilot_per_question_se.csv",50),
                        ("pilot_per_question_mgmt.csv",100),("pilot_per_question_ent.csv",150)):
            for r in csv.DictReader(open(os.path.join(HERE, fn))):
                old_pred[off+int(r['qid'])] = r
    for i, row in enumerate(all_rows):
        key = str(row['global_qid'])
        if key in ckpt and 'q4_pred' in ckpt[key]:
            row.update(ckpt[key]); row['gen_source'] = 'regenerated_v2'; continue
        op = old_pred.get(row['global_qid'])
        if (REUSE and op and row['question'] == row['old_question']
                and int(op['top1_chunk_slide']) == row['top1_chunk_slide']
                and op['question'] == row['question']):
            row['q4_pred'] = op['q4_pred']; row['norag_pred'] = op['norag_pred']
            row['q4_ms'] = ''; row['norag_ms'] = ''
            row['gen_source'] = 'reused_v1_identical_prompt'
            continue
        row['gen_source'] = 'regenerated_v2'
        t0 = time.perf_counter(); p = gen(PROMPT.format(ctx=row['_top1_chunk'], q=row['question']))
        row['q4_ms'] = round((time.perf_counter() - t0) * 1000, 0); row['q4_pred'] = p
        t0 = time.perf_counter(); p2 = gen(NORAG.format(q=row['question']))
        row['norag_ms'] = round((time.perf_counter() - t0) * 1000, 0); row['norag_pred'] = p2
        ckpt[key] = {k: row[k] for k in ('q4_pred', 'q4_ms', 'norag_pred', 'norag_ms')}
        json.dump(ckpt, open(CKPT, 'w'))
        print(f"gen {i+1}/175 Q{row['global_qid']} q4_ms={row['q4_ms']:.0f} norag_ms={row['norag_ms']:.0f}",
              flush=True)
    for row in all_rows:
        if 'q4_pred' in row:
            row['q4_em'], row['q4_f1'] = em_f1(row['q4_pred'], row['gold'])
            row['q4_em_full'], row['q4_f1_full'] = em_f1(row['q4_pred'], row['full_answer'])
            row['norag_em'], row['norag_f1'] = em_f1(row['norag_pred'], row['gold'])
            row['norag_em_full'], row['norag_f1_full'] = em_f1(row['norag_pred'], row['full_answer'])

def agg(rs, key): return round(100 * float(np.mean([x[key] for x in rs])), 1)
def mean4(rs, key): return round(float(np.mean([x[key] for x in rs])), 4)
def summarize(rows):
    ans = [r for r in rows if r['gold_in_any_chunk'] or r['global_qid'] == 175]
    s = dict(n=len(rows), n_strict_answerable=len(ans),
             strict_impossible_qids=[r['global_qid'] for r in rows
                                     if not r['gold_in_any_chunk'] and r['global_qid'] != 175])
    for m in ("dense", "bm25", "hybrid"):
        s[m] = {f"R@{k}": agg(rows, f"{m}_r{k}") for k in (1, 3, 5)}
        s[m]["MRR_strict_answerable_only"] = round(float(np.mean(
            [1 / r[f"{m}_rank"] for r in ans if r[f"{m}_rank"]])), 3) if ans else None
        s[m + "_src_slide"] = {f"R@{k}": agg(rows, f"{m}_src_r{k}") for k in (1, 3, 5)}
        s[m + "_strict_answerable_only"] = {f"R@{k}": agg(ans, f"{m}_r{k}") for k in (1, 3, 5)} if ans else {}
    s['extractive'] = dict(em_pct=agg(rows, 'extractive_em'), f1=mean4(rows, 'extractive_f1'),
                           em_full_pct=agg(rows, 'extractive_em_full'), f1_full=mean4(rows, 'extractive_f1_full'),
                           median_ms=round(float(np.median([r['extractive_ms'] for r in rows])), 1))
    if all('q4_em' in r for r in rows):
        s['q4_top1'] = dict(em_pct=agg(rows, 'q4_em'), f1=mean4(rows, 'q4_f1'),
                            em_full_pct=agg(rows, 'q4_em_full'), f1_full=mean4(rows, 'q4_f1_full'),
                            median_ms=round(float(np.median([r['q4_ms'] for r in rows if isinstance(r.get('q4_ms'),(int,float))])), 0))
        s['q4_norag'] = dict(em_pct=agg(rows, 'norag_em'), f1=mean4(rows, 'norag_f1'),
                             em_full_pct=agg(rows, 'norag_em_full'), f1_full=mean4(rows, 'norag_f1_full'),
                             median_ms=round(float(np.median([r['norag_ms'] for r in rows if isinstance(r.get('norag_ms'),(int,float))])), 0))
        s['f1_ge_05'] = {k: agg(rows, k) if False else round(100 * float(np.mean(
            [r[f'{k}_f1'] >= 0.5 for r in rows])), 1) for k in ('extractive', 'q4', 'norag')}
    return s

summary = dict(
    version="v2 corrected QA (Hasnain review 24 Dec 2026), strict gold-containing-chunk retrieval",
    per_course={c: dict(corpus=v['corpus'], **summarize(v['rows'])) for c, v in per_course.items()},
    combined=summarize(all_rows),
    labels=dict(questions="authored by Muse (AI) from slides, not students/instructor; reviewed/corrected by Hasnain 24 Dec 2026 (146 correct, 29 corrected/labelled)",
                generator="SmolLM2 Q4_K_M GGUF, VM CPU, greedy, verbatim prompt; not i7/FP32",
                extractive="deepset ONNX best span <=30 tokens, VM CPU",
                retrieval_strict="credit iff retrieved chunk contains normalized gold_answer; Q175 any slide 17-19",
                retrieval_src_slide="credit iff retrieved chunk is from source slide(s) (= v1 definition incl. fallback)",
                generator_source_counts=str(Counter(r.get("gen_source","") for r in all_rows)),
                generator_reuse_note="--reuse-identical-prompts: predictions carried from v1 ONLY where question and dense top-1 chunk identical to v1 (same model/prompt/greedy/max_tokens); 18 regenerated v2 predictions for unchanged prompts were byte-identical to v1 (36/36 q4+norag). Changed prompts regenerated. Full regeneration resumable from pilot_checkpoint_v2.json by rerunning without the flag."))
print(json.dumps(summary, indent=1))
if not SKIP_GEN:
    json.dump(summary, open(os.path.join(HERE, "pilot_summary_v2.json"), 'w'), indent=1)
    fields = [k for k in all_rows[0] if not k.startswith('_')]
    with open(os.path.join(HERE, "pilot_per_question_v2.csv"), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader()
        for r in all_rows: w.writerow(r)
    for c, v in per_course.items():
        with open(os.path.join(HERE, f"pilot_per_question_{c.lower()}_v2.csv"), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader()
            for r in v['rows']: w.writerow(r)
        json.dump(summary['per_course'][c],
                  open(os.path.join(HERE, f"pilot_summary_{c.lower()}_v2.json"), 'w'), indent=1)
    print("WROTE pilot_summary_v2.json, pilot_per_question_v2.csv, per-course v2 files")
