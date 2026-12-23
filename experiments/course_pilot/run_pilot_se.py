"""Course-material pilot: CCC2123 Topic 2 slides (50 slides).
Corpus: slides 3-49 (excl. seating/overview/activity admin slides 1,2,50).
Chunking per paper: 1024 chars, 128 overlap, per slide. Also slide units.
Retrieval gold: chunk from source slide containing normalized gold answer
(if none due layout interleaving, any chunk from source slide).
Extractive: deepset ONNX best span <=30 tok in context region.
Generator: SmolLM2 Q4_K_M GGUF, VM CPU, greedy, verbatim paper prompt.
"""
import subprocess, re, json, csv, time, math, os
from collections import Counter
import numpy as np
from qa_authored_se import QA_SE as QA

HERE = os.path.dirname(os.path.abspath(__file__))
HF = os.path.expanduser("~/workspace/goals/islamic-university-of-madinah-conference-paper/hidden_files/i7-v2-build/hf-clean/hub")
THREADS = 4

def slide_text(i):
    t = subprocess.check_output(['pdftotext','-layout','-f',str(i),'-l',str(i),
        os.path.expanduser('~/workspace/user/files/CCC2143_Chapter_1.pdf'),'-']).decode()
    return re.sub(r'\s+', ' ', t).strip()

slides = {i: slide_text(i) for i in range(1, 32)}
corpus_slides = list(range(2, 30))
units = [(i, slides[i]) for i in corpus_slides]  # slide-level

def chunk(text):
    out, s = [], 0
    while s < len(text):
        e = min(s+1024, len(text)); out.append(text[s:e])
        if e >= len(text): break
        s = e - 128
    return out or [""]

chunks = []  # (slide, text)
for i, t in units:
    for c in chunk(t):
        chunks.append((i, c))
print(f"slides corpus={len(units)} chunks={len(chunks)} "
      f"words={sum(len(t.split()) for _,t in units)} "
      f"empty/short slides={[i for i,t in units if len(t.split())<10]}")

# --- embedder MiniLM ONNX from HF cache ---
import glob
emb_model = glob.glob(f"{HF}/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/onnx/model.onnx")
emb_tok = glob.glob(f"{HF}/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/tokenizer.json")
print("embedder", emb_model, emb_tok)
import onnxruntime as ort
from tokenizers import Tokenizer
so = ort.SessionOptions(); so.intra_op_num_threads = THREADS
esess = ort.InferenceSession(emb_model[0], so, providers=["CPUExecutionProvider"])
etok = Tokenizer.from_file(emb_tok[0]); etok.enable_truncation(max_length=256); etok.enable_padding()
def embed(texts):
    encs = etok.encode_batch(texts)
    arr = {"input_ids":[e.ids for e in encs],"attention_mask":[e.attention_mask for e in encs],
           "token_type_ids":[e.type_ids for e in encs]}
    feed = {i.name: np.array(arr[i.name], dtype=np.int64) for i in esess.get_inputs()}
    out = esess.run(None, feed)[0]
    m = feed["attention_mask"][:,:,None].astype(np.float32)
    emb = (out*m).sum(1)/np.clip(m.sum(1),1e-9,None)
    return emb/np.linalg.norm(emb,axis=1,keepdims=True)

t0=time.time(); cemb = embed([c for _,c in chunks]); uemb = embed([t for _,t in units])
index_s = time.time()-t0

# --- BM25 ---
TOK = re.compile(r"[a-z0-9]+")
def bm25_rank(query, docs):
    dtoks = [TOK.findall(d.lower()) for d in docs]
    N=len(docs); avg=sum(len(d) for d in dtoks)/N
    df=Counter()
    for d in dtoks: df.update(set(d))
    scores=[]
    for d in dtoks:
        tf=Counter(d); s=0.0
        for w in TOK.findall(query.lower()):
            if w not in tf: continue
            idf=math.log(1+(N-df[w]+0.5)/(df[w]+0.5))
            s+=idf*tf[w]*2.5/(tf[w]+1.5*(0.25+0.75*len(d)/avg))
        scores.append(s)
    return np.argsort(-np.array(scores), kind='stable')

def norm(s): return ' '.join(re.sub(r'[^a-z0-9 ]',' ',s.lower()).split())
def gold_chunks(ans, slide):
    g=[j for j,(sl,c) in enumerate(chunks) if sl==slide and norm(ans) in norm(c)]
    return g or [j for j,(sl,c) in enumerate(chunks) if sl==slide]

rows=[]
for qi,(q,ans,slide,ty) in enumerate(QA):
    qe = embed([q])[0]
    dense = np.argsort(-(cemb@qe), kind='stable')
    bm = bm25_rank(q, [c for _,c in chunks])
    # RRF k=60
    rrf = np.zeros(len(chunks))
    for rank,j in enumerate(dense): rrf[j]+=1/(60+rank+1)
    for rank,j in enumerate(bm): rrf[j]+=1/(60+rank+1)
    hyb = np.argsort(-rrf, kind='stable')
    gold = set(gold_chunks(ans, slide))
    def rec(order,k): return int(any(j in gold for j in order[:k]))
    def firstrank(order):
        for r,j in enumerate(order,1):
            if j in gold: return r
    # slide-level dense
    udense = np.argsort(-(uemb@qe), kind='stable')
    uslides=[units[j][0] for j in udense]
    rows.append(dict(qid=qi+1, question=q, gold=ans, slide=slide, type=ty,
        dense_top=[int(chunks[j][0]) for j in dense[:5]],
        bm25_top=[int(chunks[j][0]) for j in bm[:5]],
        hybrid_top=[int(chunks[j][0]) for j in hyb[:5]],
        dense_r1=rec(dense,1),dense_r3=rec(dense,3),dense_r5=rec(dense,5),dense_rank=firstrank(dense),
        bm25_r1=rec(bm,1),bm25_r3=rec(bm,3),bm25_r5=rec(bm,5),bm25_rank=firstrank(bm),
        hybrid_r1=rec(hyb,1),hybrid_r3=rec(hyb,3),hybrid_r5=rec(hyb,5),hybrid_rank=firstrank(hyb),
        slide_dense_r1=int(usslides[0]==slide) if False else int(uslides[0]==slide),
        slide_dense_r3=int(slide in uslides[:3]), slide_dense_r5=int(slide in uslides[:5]),
        top1_chunk_slide=int(chunks[dense[0]][0]), top1_chunk=chunks[dense[0]][1]))

def agg(key): return round(100*np.mean([r[key] for r in rows]),1)
retrieval={m:{f"R@{k}":agg(f"{m}_r{k}") for k in (1,3,5)} for m in ("dense","bm25","hybrid")}
retrieval["slide_dense"]={f"R@{k}":agg(f"slide_dense_r{k}") for k in (1,3,5)}
for m in ("dense","bm25","hybrid"):
    retrieval[m]["MRR"]=round(float(np.mean([1/r[f"{m}_rank"] for r in rows])),3)
print("retrieval",retrieval)

# --- scoring ---
def norm_ans(s):
    s=s.lower(); s=re.sub(r'\b(a|an|the)\b',' ',s); s=re.sub(r'[^a-z0-9 ]',' ',s)
    return ' '.join(s.split())
def em_f1(pred,gold):
    p,g=norm_ans(pred),norm_ans(gold)
    em=int(p==g)
    pt,gt=p.split(),g.split()
    if not pt or not gt: return em,0.0
    common=Counter(pt)&Counter(gt); n=sum(common.values())
    if n==0: return em,0.0
    pr,rc=n/len(pt),n/len(gt); return em,2*pr*rc/(pr+rc)

# --- extractive ONNX ---
EXT=os.path.expanduser("~/workspace/goals/islamic-university-of-madinah-conference-paper/hidden_files/cpu-profiling-2026-12-23/models/extractive")
xsess=ort.InferenceSession(f"{EXT}/model.onnx",so,providers=["CPUExecutionProvider"])
xtok=Tokenizer.from_file(f"{EXT}/tokenizer.json")
cls_id=xtok.token_to_id("[CLS]"); sep_id=xtok.token_to_id("[SEP]")
def extract(q,ctx):
    q_ids=xtok.encode(q,add_special_tokens=False).ids
    c_ids=xtok.encode(ctx,add_special_tokens=False).ids[:512-len(q_ids)-3]
    ids=[cls_id]+q_ids+[sep_id]+c_ids+[sep_id]
    types=[0]*(len(q_ids)+2)+[1]*(len(c_ids)+1)
    feed={"input_ids":np.array([ids],dtype=np.int64),
          "attention_mask":np.ones((1,len(ids)),dtype=np.int64),
          "token_type_ids":np.array([types],dtype=np.int64)}
    feed={k:v for k,v in feed.items() if k in {i.name for i in xsess.get_inputs()}}
    sl,el=[x[0] for x in xsess.run(["start_logits","end_logits"],feed)]
    lo=len(q_ids)+2; hi=lo+len(c_ids)-1; best=(-1e18,lo,lo)
    for s in range(lo,hi+1):
        for e in range(s,min(hi,s+29)+1):
            if sl[s]+el[e]>best[0]: best=(sl[s]+el[e],s,e)
    return xtok.decode(ids[best[1]:best[2]+1]).strip()

lat=[]
for r in rows:
    t0=time.perf_counter(); pred=extract(r["question"],r["top1_chunk"])
    lat.append((time.perf_counter()-t0)*1000)
    r["extractive_pred"]=pred; r["extractive_em"],r["extractive_f1"]=em_f1(pred,r["gold"])
print("extractive EM",agg("extractive_em") if False else round(100*np.mean([r['extractive_em'] for r in rows]),1),
      "F1",round(float(np.mean([r['extractive_f1'] for r in rows])),4),
      "median_ms",round(float(np.median(lat)),1))

# --- Q4 generator VM CPU ---
PROMPT=("Answer the question using only the provided context.\n\n"
"Return ONLY the shortest answer phrase that directly answers the question.\n\n"
"Do not explain your answer.\nDo not repeat the question.\n"
"Do not add information that is not supported by the context.\n"
"For a person question, give the person's name.\n"
"For a location question, give the location.\n"
"For a year/date question, give the year/date.\n"
"For a \"what\" question, give the requested fact or phrase.\n\n"
"Context:\n{ctx}\n\nQuestion:\n{q}\n\nAnswer:")
NORAG=("Answer the question.\n\n"
"Return ONLY the shortest answer phrase that directly answers the question.\n\n"
"Do not explain your answer.\nDo not repeat the question.\n"
"Do not add unnecessary information.\n"
"For a person question, give the person's name.\n"
"For a location question, give the location.\n"
"For a year/date question, give the year/date.\n"
"For a \"what\" question, give the requested fact or phrase.\n\n"
"Question:\n{q}\n\nAnswer:")
from llama_cpp import Llama
gguf=os.path.expanduser("~/workspace/goals/islamic-university-of-madinah-conference-paper/hidden_files/cpu-profiling-2026-12-23/models/gguf/smollm2-1.7b-instruct-q4_k_m.gguf")
llm=Llama(model_path=gguf,n_ctx=1024,n_threads=THREADS,verbose=False)
def gen(prompt):
    out=llm.create_chat_completion(messages=[{"role":"user","content":prompt}],
        max_tokens=32,temperature=0.0)
    return out["choices"][0]["message"]["content"].strip().split("\n")[0].strip()
glat=[]; nlat=[]
for r in rows:
    t0=time.perf_counter(); p=gen(PROMPT.format(ctx=r["top1_chunk"],q=r["question"]))
    glat.append((time.perf_counter()-t0)*1000)
    r["q4_pred"]=p; r["q4_em"],r["q4_f1"]=em_f1(p,r["gold"])
    t0=time.perf_counter(); p2=gen(NORAG.format(q=r["question"]))
    nlat.append((time.perf_counter()-t0)*1000)
    r["norag_pred"]=p2; r["norag_em"],r["norag_f1"]=em_f1(p2,r["gold"])
    print(r["qid"],r["q4_em"],r["extractive_em"],r["norag_em"],flush=True)

summary=dict(
 corpus=dict(slides_total=31,corpus_slides=f"{corpus_slides[0]}-{corpus_slides[-1]}",
   n_slide_units=len(units),n_chunks=len(chunks),
   words=sum(len(t.split()) for _,t in units),
   short_slides=[i for i,t in units if len(t.split())<10],index_embed_s=round(index_s,2)),
 retrieval=retrieval,
 extractive=dict(em_pct=round(100*np.mean([r['extractive_em'] for r in rows]),1),
   f1=round(float(np.mean([r['extractive_f1'] for r in rows])),4),
   median_ms=round(float(np.median(lat)),1)),
 q4_top1=dict(em_pct=round(100*np.mean([r['q4_em'] for r in rows]),1),
   f1=round(float(np.mean([r['q4_f1'] for r in rows])),4),
   median_ms=round(float(np.median(glat)),0)),
 q4_norag=dict(em_pct=round(100*np.mean([r['norag_em'] for r in rows]),1),
   f1=round(float(np.mean([r['norag_f1'] for r in rows])),4),
   median_ms=round(float(np.median(nlat)),0)),
)
print(json.dumps(summary,indent=1))
json.dump(summary,open(f"{HERE}/pilot_summary_se.json","w"),indent=1)
with open(f"{HERE}/pilot_per_question_se.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k!="top1_chunk"])
    w.writeheader()
    for r in rows: w.writerow({k:v for k,v in r.items() if k!="top1_chunk"})
with open(f"{HERE}/course_qa_se_50.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["qid","question","gold_answer","source_slide","type","authored_by"])
    for i,(q,a,s,ty) in enumerate(QA,1):
        w.writerow([i,q,a,s,ty,"Muse (AI) from slides; not students/instructor"])
json.dump([dict(qid=i+1,question=q,gold_answer=a,source_slide=s,type=ty,
    authored_by="Muse (AI) from slides; not students/instructor")
    for i,(q,a,s,ty) in enumerate(QA)],open(f"{HERE}/course_qa_se_50.json","w"),indent=1)
