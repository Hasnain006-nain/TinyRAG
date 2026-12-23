#!/usr/bin/env python3
"""
TinyRAG experiment 3, Lane 1 + Lane 2 (Colab T4 GPU run).

IMPORTANT HARDWARE LABELLING
----------------------------
All inference runs on a Colab T4 **GPU**. Every timing recorded is GPU
timing (column ``inference_seconds_gpu``) and must never be reported as
CPU latency or CPU memory. This produces *answer-quality* evidence only.

Why: strict-reviewer flaws F1/F2 -- the headline extractive-vs-generative
comparison is confounded on SQuAD (reader fine-tuned on SQuAD v2 train,
answers are spans by construction) and all end-to-end evidence is one
500-question SQuAD sample with one generator.

LANE 1 -- second dataset, fair reader (SciQ)
  Dataset: allenai/sciq, validation split (1,000 rows; fields question,
  correct_answer, distractor1-3, support -- schema verified on the HF
  dataset page 23 Dec 2026). Rows with empty support/question/answer are
  filtered BEFORE sampling (support can be empty in SciQ); then 500 rows
  are sampled with pandas ``sample(n=500, random_state=42)`` on the
  filtered frame in original validation order. question_id keeps the
  original validation row index (``sciq_val_<idx>``) so the sample is
  exactly reproducible from the recorded dataset revision.
  Corpus: the sampled supports, exact-duplicate supports de-duplicated
  into one document (as SQuAD contexts were), chunked 1024 chars /
  128 overlap -- identical chunking to experiments 1-2.
  Gold for retrieval: any chunk of the question's own support document
  (SciQ correct_answer is NOT guaranteed to be a verbatim span of the
  support, unlike SQuAD; verbatim containment is recorded per question
  as ``gold_answer_in_support`` and used for a summary split).
  Retrieval (all 500): MiniLM top-1, BM25 top-1, hybrid RRF(k=60) top-1
  rankings -> Recall@1/3/5/10, MRR, paired hit@1 McNemar, bootstrap
  MRR/Recall@1 differences.
  End-to-end default conditions (500 each):
    sciq_smollm_minilm_top1      SmolLM2-1.7B on MiniLM top-1 chunk
    sciq_extractive_minilm_top1  deepset/minilm-uncased-squad2 on the
                                 SAME MiniLM top-1 chunk. This reader was
                                 fine-tuned on SQuAD v2 train, NOT on SciQ,
                                 so on SciQ the reader-vs-generator contest
                                 is no longer trained-on-the-benchmark
                                 (backbone pretraining exposure to SciQ text
                                 cannot be ruled out; state that caveat).
    sciq_smollm_gold_support     SmolLM2 on the whole gold support
    sciq_smollm_no_rag           SmolLM2, question only
  Optional (flag, off by default): sciq_smollm_bm25_top1 and
  sciq_smollm_hybrid_rrf_top1 generative conditions (+1,000 generations)
  if end-to-end retriever comparison on SciQ is wanted.

LANE 2 -- second generator (SQuAD, original sample)
  Generator: Qwen/Qwen2.5-1.5B-Instruct (1.5B, ungated, Apache-2.0 --
  verified via HF search 23 Dec 2026; similar size class to SmolLM2-1.7B,
  unlike Llama-3.2 instruct repos which are gated).
  Same seed-42 SQuAD sample (asserted 500 questions / 447 contexts /
  529 chunks), same MiniLM retrieval, same prompt text, greedy, 32 max
  new tokens, FP32. Each model uses its own native chat template (as in
  experiments 1-2); template difference is part of the deployed-model
  comparison and is recorded in run_metadata.json.
    squad_qwen_minilm_top1       Qwen on MiniLM top-1 chunk
    squad_qwen_gold_passage      Qwen on whole gold passage
  Paired vs experiment-1 SmolLM2 per-question CSVs
  (per_question_minilm_top1.csv / per_question_gold_passage.csv) searched
  in the output dir then its parent, or given via flags. If absent, the
  summary records that explicitly instead of inventing a comparison.

Statistics: EM with Wilson 95% CI; F1 mean with paired/unpaired bootstrap
95% CI (10,000 resamples, seed 42); exact two-sided McNemar with
discordant counts for pre-specified primary contrasts; Holm-adjusted p
within the primary-contrast family and within the SciQ retrieval family.

Checkpointing: one CSV per condition, one row appended+flushed per
question; re-running resumes and skips finished question ids. Rows whose
prediction is an inference error are dropped on resume and retried.
HF revisions (dataset + every model) are resolved and pinned at start,
recorded in run_metadata.json; a resume that resolves different
revisions stops unless --allow-revision-change is given.

Usage (Colab):  python tinyrag_experiment3_lane1_lane2.py --output-dir <dir>
Local checks:   python tinyrag_experiment3_lane1_lane2.py --self-test
                python tinyrag_experiment3_lane1_lane2.py --retrieval-only \
                    --skip-minilm --squad-json dev-v1.1.json \
                    --sciq-jsonl sciq_validation.jsonl --output-dir /tmp/out3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import string
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Config (identical to experiments 1-2 where it matters)
# --------------------------------------------------------------------------
SEED = 42
EVAL_SIZE = 500
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128
MAX_NEW_TOKENS = 32
RRF_K = 60
SMOLLM_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
QWEN_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
RETRIEVER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
READER_NAME = "deepset/minilm-uncased-squad2"
SCIQ_DATASET = "allenai/sciq"
SCIQ_SPLIT = "validation"
READER_MAX_LEN = 512
READER_STRIDE = 128
READER_MAX_ANSWER_TOKENS = 30
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
SQUAD_EXPECTED = {"questions": 500, "contexts": 447, "chunks_1024": 529}

DEFAULT_CONDITIONS = [
    "sciq_smollm_minilm_top1",
    "sciq_extractive_minilm_top1",
    "sciq_smollm_gold_support",
    "sciq_smollm_no_rag",
    "squad_qwen_minilm_top1",
    "squad_qwen_gold_passage",
]
OPTIONAL_CONDITIONS = ["sciq_smollm_bm25_top1", "sciq_smollm_hybrid_rrf_top1"]
ALL_CONDITIONS = DEFAULT_CONDITIONS + OPTIONAL_CONDITIONS
# condition -> (dataset, answerer key, context kind)
CONDITION_SPEC = {
    "sciq_smollm_minilm_top1": ("sciq", "smollm", "minilm_top1"),
    "sciq_smollm_bm25_top1": ("sciq", "smollm", "bm25_top1"),
    "sciq_smollm_hybrid_rrf_top1": ("sciq", "smollm", "hybrid_top1"),
    "sciq_extractive_minilm_top1": ("sciq", "extractive", "minilm_top1"),
    "sciq_smollm_gold_support": ("sciq", "smollm", "gold_doc"),
    "sciq_smollm_no_rag": ("sciq", "smollm", "no_rag"),
    "squad_qwen_minilm_top1": ("squad", "qwen", "minilm_top1"),
    "squad_qwen_gold_passage": ("squad", "qwen", "gold_doc"),
}
ANSWERER_MODELS = {"smollm": SMOLLM_NAME, "qwen": QWEN_NAME,
                   "extractive": READER_NAME}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Metrics + statistics (identical definitions to experiments 1-2)
# --------------------------------------------------------------------------
def normalize_answer(text) -> str:
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, gold) -> int:
    return int(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction, gold) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def score_prediction(prediction, first_gold, all_golds) -> dict:
    return {
        "exact_match": exact_match(prediction, first_gold),
        "token_f1": token_f1(prediction, first_gold),
        "exact_match_max": max(exact_match(prediction, g) for g in all_golds),
        "token_f1_max": max(token_f1(prediction, g) for g in all_golds),
    }


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [float("nan"), float("nan")]
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [centre - half, centre + half]


def mcnemar_exact(em_a, em_b) -> dict:
    """Exact two-sided McNemar for paired binary arrays a (reference) vs b."""
    a, b = np.asarray(em_a), np.asarray(em_b)
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    n_disc = a_only + b_only
    if n_disc == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / 2 ** n_disc
        p = min(1.0, 2 * tail)
    return {"reference_only_correct": a_only, "other_only_correct": b_only,
            "discordant": n_disc, "exact_two_sided_p": p}


def _bootstrap_means(values, n_boot=10000, seed=SEED):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return v[idx].mean(axis=1)


def bootstrap_mean_ci(values, n_boot=10000, seed=SEED) -> dict:
    means = _bootstrap_means(values, n_boot, seed)
    return {"mean": float(np.mean(values)),
            "bootstrap_95_ci": [float(np.percentile(means, 2.5)),
                                float(np.percentile(means, 97.5))],
            "n_bootstrap": n_boot, "seed": seed}


def paired_bootstrap_diff(values_a, values_b, n_boot=10000, seed=SEED) -> dict:
    """Paired bootstrap of mean(b - a), resampling questions."""
    diffs = np.asarray(values_b, dtype=float) - np.asarray(values_a, dtype=float)
    means = _bootstrap_means(diffs, n_boot, seed)
    return {"mean_diff_other_minus_reference": float(diffs.mean()),
            "bootstrap_95_ci": [float(np.percentile(means, 2.5)),
                                float(np.percentile(means, 97.5))],
            "n_bootstrap": n_boot, "seed": seed}


def holm_adjust(pvalues: dict) -> dict:
    """Holm step-down adjusted p-values for a {name: p} family."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, (m - rank) * p)
        adjusted[name] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------
# Prompts (verbatim experiment-1/repo prompts; identical for both generators)
# --------------------------------------------------------------------------
def build_rag_prompt(question, context):
    return f"""Answer the question using only the provided context.

Return ONLY the shortest answer phrase that directly answers the question.

Do not explain your answer.
Do not repeat the question.
Do not add information that is not supported by the context.
For a person question, give the person's name.
For a location question, give the location.
For a year/date question, give the year/date.
For a "what" question, give the requested fact or phrase.

Context:
{context}

Question:
{question}

Answer:"""


def build_baseline_prompt(question):
    return f"""Answer the question.

Return ONLY the shortest answer phrase that directly answers the question.

Do not explain your answer.
Do not repeat the question.
Do not add unnecessary information.
For a person question, give the person's name.
For a location question, give the location.
For a year/date question, give the year/date.
For a "what" question, give the requested fact or phrase.

Question:
{question}

Answer:"""


# --------------------------------------------------------------------------
# Chunking + retrieval (identical to experiments 1-2)
# --------------------------------------------------------------------------
def chunk_documents(documents: pd.DataFrame) -> pd.DataFrame:
    """documents: doc_id, title, context. 1024 chars / 128 overlap."""
    chunks = []
    for doc in documents.itertuples():
        text, start, num = str(doc.context), 0, 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunks.append({"chunk_id": len(chunks), "doc_id": int(doc.doc_id),
                           "title": doc.title, "chunk_number": num,
                           "start": start, "end": end, "text": text[start:end]})
            num += 1
            if end >= len(text):
                break
            start = end - CHUNK_OVERLAP
    return pd.DataFrame(chunks)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def bm25_orders(questions, chunk_texts):
    """Okapi BM25 k1=1.5, b=0.75 (audit/experiment-1 formula)."""
    ctoks = [_TOKEN_RE.findall(t.lower()) for t in chunk_texts]
    n = len(ctoks)
    avgdl = float(np.mean([len(t) for t in ctoks]))
    dfreq = Counter()
    for t in ctoks:
        dfreq.update(set(t))
    idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in dfreq.items()}
    tf_list = [Counter(t) for t in ctoks]
    doc_len = np.array([len(t) for t in ctoks], dtype=float)
    postings = defaultdict(list)
    for j, tf in enumerate(tf_list):
        for w, f in tf.items():
            postings[w].append((j, f))
    orders = []
    for question in questions:
        scores = np.zeros(n)
        for w in set(_TOKEN_RE.findall(question.lower())):
            if w not in idf:
                continue
            for j, f in postings[w]:
                scores[j] += idf[w] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * doc_len[j] / avgdl))
        orders.append(np.argsort(-scores, kind="stable"))
    return orders


def rrf_order(order_a, order_b, k: int = RRF_K):
    n = len(order_a)
    score = np.zeros(n)
    for order in (order_a, order_b):
        ranks = np.empty(n, dtype=float)
        ranks[np.asarray(order)] = np.arange(1, n + 1)
        score += 1.0 / (k + ranks)
    return np.argsort(-score, kind="stable")


def gold_ranks(orders, gold_chunk_ids):
    ranks = []
    for qi, order in enumerate(orders):
        pos = {int(cid): k + 1 for k, cid in enumerate(order)}
        ranks.append(min(pos[g] for g in gold_chunk_ids[qi]))
    return ranks


def retrieval_summary(ranks) -> dict:
    r = np.asarray(ranks, dtype=float)
    return {"recall_at_1": float((r <= 1).mean()),
            "recall_at_3": float((r <= 3).mean()),
            "recall_at_5": float((r <= 5).mean()),
            "recall_at_10": float((r <= 10).mean()),
            "mrr": float((1.0 / r).mean()),
            "mean_first_gold_rank": float(r.mean())}


def resolve_model_revision(repo_id: str) -> str:
    from huggingface_hub import HfApi
    sha = HfApi().model_info(repo_id).sha
    if not sha:
        raise RuntimeError(f"Could not resolve revision for {repo_id}")
    return sha


def resolve_dataset_revision(repo_id: str) -> str:
    from huggingface_hub import HfApi
    sha = HfApi().dataset_info(repo_id).sha
    if not sha:
        raise RuntimeError(f"Could not resolve revision for dataset {repo_id}")
    return sha


# --------------------------------------------------------------------------
# Data: SciQ (Lane 1) and SQuAD seed-42 sample (Lane 2)
# --------------------------------------------------------------------------
def load_sciq(revision, jsonl_path: Path | None):
    """Returns (df, provenance dict). df keeps original validation index."""
    if jsonl_path is not None:
        rows = [json.loads(line) for line in
                Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)
        provenance = {"source": f"local jsonl {jsonl_path}",
                      "sha256": hashlib.sha256(Path(jsonl_path).read_bytes()).hexdigest()}
    else:
        from datasets import load_dataset
        ds = load_dataset(SCIQ_DATASET, split=SCIQ_SPLIT, revision=revision)
        df = ds.to_pandas()
        provenance = {"source": f"hf {SCIQ_DATASET} split={SCIQ_SPLIT}",
                      "revision": revision}
    required = {"question", "correct_answer", "support"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"SciQ schema mismatch, missing columns {missing}; "
                           f"got {list(df.columns)}. Stopping.")
    df = df.reset_index(drop=True)
    df["source_index"] = range(len(df))
    provenance["split_rows"] = int(len(df))
    return df, provenance


def build_sciq_sample(df: pd.DataFrame):
    """Filter empty support/question/answer, sample 500 seed 42, build corpus.

    Returns (ev, documents, chunks_df, info). ev columns mirror the SQuAD
    frame: id, question, context (=support), answer, all_answers, doc_id,
    gold_chunk_ids (all chunks of the gold support document)."""
    def _nonempty(s):
        return s.fillna("").astype(str).str.strip().str.len() > 0
    keep = _nonempty(df["support"]) & _nonempty(df["question"]) & _nonempty(df["correct_answer"])
    filtered = df[keep].reset_index(drop=True)
    info = {"rows_before_filter": int(len(df)),
            "rows_after_nonempty_filter": int(len(filtered)),
            "rows_dropped_empty": int(len(df) - len(filtered)),
            "filter": "support, question and correct_answer all non-empty after strip, "
                      "applied before sampling",
            "sampling": f"pandas sample(n={EVAL_SIZE}, random_state={SEED}) on filtered "
                        "frame in original validation order"}
    if len(filtered) < EVAL_SIZE:
        raise RuntimeError(f"Only {len(filtered)} SciQ rows with non-empty support; "
                           f"cannot sample {EVAL_SIZE}. Stopping.")
    ev = filtered.sample(n=EVAL_SIZE, random_state=SEED).reset_index(drop=True)
    ev["sample_order"] = range(len(ev))
    ev["id"] = "sciq_val_" + ev["source_index"].astype(str)
    ev["context"] = ev["support"].astype(str)
    ev["answer"] = ev["correct_answer"].astype(str)
    ev["all_answers"] = ev["answer"].apply(lambda a: [a])
    ev["title"] = "sciq_support"

    documents = (ev[["title", "context"]]
                 .drop_duplicates(subset=["context"])
                 .reset_index(drop=True))
    documents.insert(0, "doc_id", range(len(documents)))
    ctx_to_doc = dict(zip(documents["context"], documents["doc_id"]))
    ev["doc_id"] = ev["context"].map(ctx_to_doc).astype(int)
    chunks_df = chunk_documents(documents)

    by_doc = defaultdict(list)
    for c in chunks_df.itertuples():
        by_doc[c.doc_id].append(c.chunk_id)
    ev["gold_chunk_ids"] = [set(by_doc[int(d)]) for d in ev["doc_id"]]
    ev["gold_answer_in_support"] = [
        int(normalize_answer(a) in normalize_answer(s)) if normalize_answer(a) else 0
        for a, s in zip(ev["answer"], ev["context"])]
    info.update({"questions": int(len(ev)),
                 "unique_supports": int(len(documents)),
                 "chunks_1024": int(len(chunks_df)),
                 "gold_answer_verbatim_in_support_n": int(ev["gold_answer_in_support"].sum()),
                 "support_chars_median": float(ev["context"].str.len().median()),
                 "support_chars_max": int(ev["context"].str.len().max())})
    log(f"SciQ sample: {info}")
    return ev, documents, chunks_df, info


def load_squad(squad_json: Path | None, cache_dir: Path) -> pd.DataFrame:
    if squad_json is None:
        squad_json = cache_dir / "dev-v1.1.json"
        if not squad_json.exists():
            log(f"Downloading SQuAD dev-v1.1 from {SQUAD_URL}")
            urllib.request.urlretrieve(SQUAD_URL, squad_json)
    data = json.loads(Path(squad_json).read_text(encoding="utf-8"))["data"]
    rows = []
    for article in data:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                rows.append({
                    "id": qa["id"], "title": article["title"],
                    "question": qa["question"], "context": para["context"],
                    "answer": qa["answers"][0]["text"],
                    "answer_start": qa["answers"][0]["answer_start"],
                    "all_answers": [a["text"] for a in qa["answers"]],
                })
    return pd.DataFrame(rows)


def build_squad_sample(df: pd.DataFrame):
    """Exact experiment-1/2 sample; asserted 500/447/529."""
    ev = df.sample(n=EVAL_SIZE, random_state=SEED).reset_index(drop=True)
    ev["sample_order"] = range(len(ev))
    documents = (ev[["title", "context"]]
                 .drop_duplicates(subset=["context"])
                 .reset_index(drop=True))
    documents.insert(0, "doc_id", range(len(documents)))
    ctx_to_doc = dict(zip(documents["context"], documents["doc_id"]))
    ev["doc_id"] = ev["context"].map(ctx_to_doc).astype(int)
    ev["answer_end"] = ev["answer_start"] + ev["answer"].str.len()
    chunks_df = chunk_documents(documents)
    got = {"questions": len(ev), "contexts": len(documents),
           "chunks_1024": len(chunks_df)}
    if got != SQUAD_EXPECTED:
        raise RuntimeError(f"SQuAD seed-42 sample did NOT reproduce: got {got}, "
                           f"expected {SQUAD_EXPECTED}. Stopping.")
    log(f"SQuAD sample reproduced exactly: {got}")
    by_doc = defaultdict(list)
    for c in chunks_df.itertuples():
        by_doc[c.doc_id].append(c)
    gold_chunk_ids = [{c.chunk_id for c in by_doc[q.doc_id]
                       if c.start <= q.answer_start and c.end >= q.answer_end}
                      for q in ev.itertuples()]
    if not all(gold_chunk_ids):
        raise RuntimeError("Some SQuAD questions have no gold chunk; sample mismatch.")
    ev["gold_chunk_ids"] = gold_chunk_ids
    ev["gold_answer_in_support"] = 1  # SQuAD answers are spans of the passage
    return ev, documents, chunks_df


def minilm_orders_multi(datasets_qc, revision, device):
    """datasets_qc: {name: (questions, chunk_texts)}. Loads MiniLM once."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(RETRIEVER_NAME, revision=revision, device=device)
    out = {}
    for name, (questions, chunk_texts) in datasets_qc.items():
        chunk_emb = model.encode(chunk_texts, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
        q_emb = model.encode(list(questions), normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
        scores = q_emb @ chunk_emb.T
        out[name] = [np.argsort(-scores[qi], kind="stable")
                     for qi in range(len(questions))]
    del model
    return out


def compute_retrieval(ev, chunks_df, minilm_ord):
    """BM25 + (MiniLM) + hybrid rankings, ranks, metrics for one dataset."""
    chunk_texts = list(chunks_df["text"])
    gold_ids = list(ev["gold_chunk_ids"])
    bm25_ord = bm25_orders(ev["question"], chunk_texts)
    bm25_rank = gold_ranks(bm25_ord, gold_ids)
    result = {"bm25_orders": bm25_ord, "bm25_rank": bm25_rank,
              "minilm_orders": minilm_ord, "minilm_rank": [-1] * len(ev),
              "hybrid_orders": None, "hybrid_rank": [-1] * len(ev)}
    metrics = {"bm25_1024": retrieval_summary(bm25_rank),
               "minilm_1024": None, "hybrid_rrf_k60_1024": None}
    if minilm_ord is not None:
        result["minilm_rank"] = gold_ranks(minilm_ord, gold_ids)
        hybrid_ord = [rrf_order(minilm_ord[i], bm25_ord[i], k=RRF_K)
                      for i in range(len(ev))]
        result["hybrid_orders"] = hybrid_ord
        result["hybrid_rank"] = gold_ranks(hybrid_ord, gold_ids)
        metrics["minilm_1024"] = retrieval_summary(result["minilm_rank"])
        metrics["hybrid_rrf_k60_1024"] = retrieval_summary(result["hybrid_rank"])
    return result, metrics


def retrieval_paired(retrieval) -> dict:
    """Paired hit@1 McNemar + bootstrap MRR/Recall@1 diffs (SciQ family)."""
    if retrieval["minilm_orders"] is None:
        return {"status": "minilm_skipped"}
    ranks = {k: np.asarray(retrieval[f"{k}_rank"], dtype=float)
             for k in ("minilm", "bm25", "hybrid")}
    pairs = [("minilm", "bm25"), ("minilm", "hybrid"), ("bm25", "hybrid")]
    out, pvals = {}, {}
    for ref, other in pairs:
        name = f"{other}_vs_{ref}"
        mc = mcnemar_exact((ranks[ref] <= 1).astype(int),
                           (ranks[other] <= 1).astype(int))
        out[name] = {
            "hit_at_1_mcnemar": mc,
            "recall_at_1_diff": paired_bootstrap_diff(
                (ranks[ref] <= 1).astype(float), (ranks[other] <= 1).astype(float)),
            "mrr_diff": paired_bootstrap_diff(1.0 / ranks[ref], 1.0 / ranks[other]),
        }
        pvals[name] = mc["exact_two_sided_p"]
    adjusted = holm_adjust(pvals)
    for name in out:
        out[name]["hit_at_1_mcnemar"]["holm_adjusted_p"] = adjusted[name]
    out["_holm_family"] = ("SciQ retrieval hit@1: bm25_vs_minilm, "
                           "hybrid_vs_minilm, hybrid_vs_bm25")
    return out


# --------------------------------------------------------------------------
# Answerers (GPU): generative (SmolLM2/Qwen) and extractive reader
# --------------------------------------------------------------------------
class Generator:
    """FP32, greedy, 32 tokens, batch 1 -- identical decoding for both
    generators; each uses its own native chat template if it has one."""

    def __init__(self, model_name, revision, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.model_name = model_name
        self.revision = revision
        log(f"Loading {model_name} @ {str(revision)[:12]}... FP32 on {device} (GPU)")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision,
            dtype=torch.float32, low_cpu_mem_usage=True)
        self.model.to(device)
        self.model.eval()
        self.has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))

    def answer(self, question, context, prompt_kind="rag"):
        torch, tok = self.torch, self.tokenizer
        prompt = (build_baseline_prompt(question) if prompt_kind == "no_rag"
                  else build_rag_prompt(question, context))
        if self.has_chat_template:
            formatted = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)
            encoded = tok(formatted, return_tensors="pt", add_special_tokens=False)
        else:
            encoded = tok(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in encoded.items()}
        input_len = inputs["input_ids"].shape[1]
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                num_beams=1, use_cache=True,
                pad_token_id=(tok.pad_token_id if tok.pad_token_id is not None
                              else tok.eos_token_id),
                eos_token_id=tok.eos_token_id)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        out_tokens = generated[0, input_len:]
        text = tok.decode(out_tokens, skip_special_tokens=True).strip()
        return text, seconds, int(input_len), int(len(out_tokens)), {}

    def free(self):
        import gc
        del self.model
        gc.collect()
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()


def best_span(start_logits, end_logits, valid_mask,
              max_answer_tokens: int = READER_MAX_ANSWER_TOKENS):
    s = np.asarray(start_logits, dtype=float)
    e = np.asarray(end_logits, dtype=float)
    valid = np.asarray(valid_mask, dtype=bool)
    s = np.where(valid, s, -np.inf)
    e = np.where(valid, e, -np.inf)
    best = (-np.inf, 0, 0)
    for i in range(len(s)):
        if not np.isfinite(s[i]):
            continue
        j_max = min(len(e), i + max_answer_tokens)
        j = i + int(np.argmax(e[i:j_max]))
        if np.isfinite(e[j]) and s[i] + e[j] > best[0]:
            best = (float(s[i] + e[j]), i, j)
    return best[1], best[2], best[0]


class ExtractiveReader:
    """deepset/minilm-uncased-squad2: SQuAD v2 fine-tuned, NOT SciQ-trained.
    Always returns the best non-empty span <=30 tokens."""

    def __init__(self, revision, device):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.torch = torch
        self.device = device
        self.model_name = READER_NAME
        self.revision = revision
        log(f"Loading extractive reader {READER_NAME} @ {str(revision)[:12]}... "
            f"on {device} (GPU)")
        self.tokenizer = AutoTokenizer.from_pretrained(READER_NAME, revision=revision)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            READER_NAME, revision=revision)
        self.model.to(device)
        self.model.eval()

    def answer(self, question, context, prompt_kind="rag"):
        torch, tok = self.torch, self.tokenizer
        enc = tok(question, context, truncation="only_second",
                  max_length=READER_MAX_LEN, stride=READER_STRIDE,
                  return_overflowing_tokens=True, return_offsets_mapping=True,
                  padding=False)
        n_windows = len(enc["input_ids"])
        total_tokens = int(sum(len(x) for x in enc["input_ids"]))
        best = None
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            for w in range(n_windows):
                ids = torch.tensor([enc["input_ids"][w]], device=self.device)
                attn = torch.tensor([enc["attention_mask"][w]], device=self.device)
                kwargs = {"input_ids": ids, "attention_mask": attn}
                if "token_type_ids" in enc:
                    kwargs["token_type_ids"] = torch.tensor(
                        [enc["token_type_ids"][w]], device=self.device)
                out = self.model(**kwargs)
                seq_ids = enc.sequence_ids(w)
                valid = [sid == 1 for sid in seq_ids]
                i, j, score = best_span(
                    out.start_logits[0].float().cpu().numpy(),
                    out.end_logits[0].float().cpu().numpy(), valid)
                offsets = enc["offset_mapping"][w]
                cand = (score, int(offsets[i][0]), int(offsets[j][1]), j - i + 1)
                if best is None or cand[0] > best[0]:
                    best = cand
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        score, c0, c1, span_len = best
        text = context[c0:c1].strip()
        return text, seconds, total_tokens, int(span_len), {
            "span_start_char": c0, "span_end_char": c1,
            "span_score": float(score), "reader_windows": n_windows}

    def free(self):
        import gc
        del self.model
        gc.collect()
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Per-condition checkpointed run
# --------------------------------------------------------------------------
ROW_FIELDS = [
    "dataset", "question_id", "sample_order", "condition", "question",
    "gold_answer_first", "gold_answers_all", "gold_answer_in_support",
    "prediction", "exact_match", "token_f1", "exact_match_max", "token_f1_max",
    "n_passages", "context_doc_ids", "context_chunk_ids", "context_text",
    "gold_answer_in_context",
    "minilm_gold_rank", "minilm_hit_top1", "minilm_hit_top5",
    "bm25_gold_rank", "bm25_hit_top1", "bm25_hit_top5",
    "hybrid_gold_rank", "hybrid_hit_top1", "hybrid_hit_top5",
    "answerer", "inference_seconds_gpu", "input_tokens", "output_tokens",
    "span_start_char", "span_end_char", "span_score", "reader_windows",
    "device", "model_revision",
]
ERROR_PREFIX = "[INFERENCE_ERROR:"


def _load_checkpoint(path: Path):
    """Return set of finished question_ids; drop+rewrite error rows so a
    resume retries them instead of treating failures as results."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    df = pd.read_csv(path, dtype={"question_id": str})
    if "prediction" in df.columns:
        bad = df["prediction"].astype(str).str.startswith(ERROR_PREFIX)
        if bad.any():
            log(f"{path.name}: dropping {int(bad.sum())} inference-error rows "
                "for retry on resume")
            df = df[~bad]
            df.to_csv(path, index=False)
    return set(df["question_id"].astype(str))


def run_condition(condition, dataset_name, ev, contexts, retrieval, answerer,
                  revision, out_dir, limit=None):
    """contexts: per-question dict(n_passages, doc_ids, chunk_ids, text,
    prompt_kind). Appends one CSV row per question; resumes by question_id."""
    path = out_dir / f"per_question_{condition}.csv"
    done = _load_checkpoint(path)
    if done:
        log(f"{condition}: resuming, {len(done)} questions already done")
    rows = list(ev.itertuples())
    if limit:
        rows = rows[:limit]
    todo = [(i, q) for i, q in enumerate(rows) if str(q.id) not in done]
    log(f"{condition}: {len(todo)} to run, {len(rows) - len(todo)} skipped (checkpoint)")
    new_file = not path.exists() or path.stat().st_size == 0
    t0 = time.perf_counter()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        if new_file:
            writer.writeheader()
        for done_i, (i, q) in enumerate(todo, 1):
            ctx = contexts[i]
            try:
                answer, seconds, in_tok, out_tok, extra = answerer.answer(
                    q.question, ctx["text"], prompt_kind=ctx["prompt_kind"])
            except Exception as exc:  # recorded, dropped+retried on resume
                answer, seconds, in_tok, out_tok, extra = (
                    f"{ERROR_PREFIX} {exc}]", float("nan"), -1, -1, {})
            scores = score_prediction(answer, q.answer, q.all_answers)
            writer.writerow({
                "dataset": dataset_name, "question_id": q.id,
                "sample_order": int(q.sample_order), "condition": condition,
                "question": q.question,
                "gold_answer_first": q.answer,
                "gold_answers_all": json.dumps(q.all_answers),
                "gold_answer_in_support": int(q.gold_answer_in_support),
                "prediction": answer, **scores,
                "n_passages": ctx["n_passages"],
                "context_doc_ids": json.dumps(ctx["doc_ids"]),
                "context_chunk_ids": json.dumps(ctx["chunk_ids"]),
                "context_text": ctx["text"],
                "gold_answer_in_context": int(
                    normalize_answer(q.answer) in normalize_answer(ctx["text"]))
                if ctx["text"] else 0,
                "minilm_gold_rank": retrieval["minilm_rank"][i],
                "minilm_hit_top1": int(0 < retrieval["minilm_rank"][i] <= 1),
                "minilm_hit_top5": int(0 < retrieval["minilm_rank"][i] <= 5),
                "bm25_gold_rank": retrieval["bm25_rank"][i],
                "bm25_hit_top1": int(retrieval["bm25_rank"][i] <= 1),
                "bm25_hit_top5": int(retrieval["bm25_rank"][i] <= 5),
                "hybrid_gold_rank": retrieval["hybrid_rank"][i],
                "hybrid_hit_top1": int(0 < retrieval["hybrid_rank"][i] <= 1),
                "hybrid_hit_top5": int(0 < retrieval["hybrid_rank"][i] <= 5),
                "answerer": answerer.model_name,
                "inference_seconds_gpu": seconds,
                "input_tokens": in_tok, "output_tokens": out_tok,
                "span_start_char": extra.get("span_start_char", ""),
                "span_end_char": extra.get("span_end_char", ""),
                "span_score": extra.get("span_score", ""),
                "reader_windows": extra.get("reader_windows", ""),
                "device": answerer.device,
                "model_revision": revision,
            })
            fh.flush()
            if done_i % 25 == 0 or done_i == len(todo):
                rate = done_i / max(time.perf_counter() - t0, 1e-9)
                eta_min = (len(todo) - done_i) / rate / 60 if rate else float("nan")
                log(f"{condition}: {done_i}/{len(todo)} "
                    f"({rate:.2f} q/s GPU, ETA {eta_min:.1f} min)")
    return path


def build_contexts(ev, documents, chunks_df, retrieval):
    chunk_by_id = chunks_df.set_index("chunk_id")
    doc_text = dict(zip(documents["doc_id"], documents["context"]))

    def chunk_ctx(chunk_ids):
        ids = [int(c) for c in chunk_ids]
        return {"n_passages": len(ids),
                "doc_ids": [int(chunk_by_id.loc[c, "doc_id"]) for c in ids],
                "chunk_ids": ids, "prompt_kind": "rag",
                "text": str(chunk_by_id.loc[ids[0], "text"])}

    contexts = {}
    if retrieval["minilm_orders"] is not None:
        contexts["minilm_top1"] = [chunk_ctx(retrieval["minilm_orders"][i][:1])
                                   for i in range(len(ev))]
        contexts["hybrid_top1"] = [chunk_ctx(retrieval["hybrid_orders"][i][:1])
                                   for i in range(len(ev))]
    contexts["bm25_top1"] = [chunk_ctx(retrieval["bm25_orders"][i][:1])
                             for i in range(len(ev))]
    contexts["gold_doc"] = [{"n_passages": 1, "doc_ids": [int(q.doc_id)],
                             "chunk_ids": [], "prompt_kind": "rag",
                             "text": str(doc_text[q.doc_id])}
                            for q in ev.itertuples()]
    contexts["no_rag"] = [{"n_passages": 0, "doc_ids": [], "chunk_ids": [],
                           "prompt_kind": "no_rag", "text": ""}
                          for _ in range(len(ev))]
    return contexts


# --------------------------------------------------------------------------
# Summary: Wilson/bootstrap CIs, pre-specified primary contrasts + Holm
# --------------------------------------------------------------------------
def _split(df, mask):
    sub = df[mask]
    return {"n_questions": int(len(sub)),
            "exact_match_pct": 100 * sub["exact_match"].mean() if len(sub) else None,
            "exact_match_wilson95_pct": (
                [100 * x for x in wilson_ci(int(sub["exact_match"].sum()), len(sub))]
                if len(sub) else None),
            "token_f1": float(sub["token_f1"].mean()) if len(sub) else None}


def _paired(ref_df, other_df):
    ref = ref_df.set_index("question_id").sort_index()
    other = other_df.set_index("question_id").sort_index()
    common = ref.index.intersection(other.index)
    if len(common) == 0:
        return {"status": "no_common_question_ids"}
    return {
        "n_paired": int(len(common)),
        "reference_exact_match_pct": 100 * float(ref.loc[common, "exact_match"].mean()),
        "other_exact_match_pct": 100 * float(other.loc[common, "exact_match"].mean()),
        "mcnemar_em": mcnemar_exact(ref.loc[common, "exact_match"],
                                    other.loc[common, "exact_match"]),
        "f1_diff": paired_bootstrap_diff(ref.loc[common, "token_f1"],
                                         other.loc[common, "token_f1"]),
        "em_diff_pp": paired_bootstrap_diff(
            100 * ref.loc[common, "exact_match"].astype(float),
            100 * other.loc[common, "exact_match"].astype(float)),
    }


def find_external(out_dir: Path, explicit, filename):
    candidates = ([Path(explicit)] if explicit else
                  [out_dir / filename, out_dir.parent / filename])
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c
    return None


def build_summary(out_dir, conditions, retrieval_info=None,
                  smollm_top1_csv=None, smollm_gold_csv=None):
    frames = {}
    for cond in ALL_CONDITIONS:
        p = out_dir / f"per_question_{cond}.csv"
        if p.exists() and p.stat().st_size > 0:
            df = pd.read_csv(p, dtype={"question_id": str})
            df = df[~df["prediction"].astype(str).str.startswith(ERROR_PREFIX)]
            if len(df):
                frames[cond] = df
    if not frames and not retrieval_info:
        log("No per-condition files found; summary skipped")
        return None

    summary = {
        "hardware_note": "Inference ran on GPU (Colab T4). "
                         "inference_seconds_gpu is GPU time, never CPU latency/memory. "
                         "Quality evidence only.",
        "lane1_note": "SciQ validation, non-empty-support filter then 500 sampled "
                      "seed 42. Extractive reader deepset/minilm-uncased-squad2 was "
                      "fine-tuned on SQuAD v2 train, not SciQ; backbone pretraining "
                      "exposure to SciQ text cannot be ruled out. SciQ answers are "
                      "not guaranteed verbatim spans of the support "
                      "(gold_answer_in_support split reported).",
        "lane2_note": f"Second generator {QWEN_NAME} (ungated, Apache-2.0) vs "
                      f"{SMOLLM_NAME} on the identical SQuAD seed-42 sample, prompt "
                      "text, greedy decoding, FP32; each model uses its native "
                      "chat template.",
        "conditions": {},
    }
    if retrieval_info:
        summary["retrieval"] = retrieval_info
    rows = []
    for cond, df in frames.items():
        em_n, n = int(df["exact_match"].sum()), len(df)
        f1_ci = bootstrap_mean_ci(df["token_f1"])
        entry = {
            "dataset": str(df["dataset"].iloc[0]) if "dataset" in df else None,
            "answerer": str(df["answerer"].iloc[0]),
            "n_questions": n,
            "exact_match_pct": 100 * df["exact_match"].mean(),
            "exact_match_wilson95_pct": [100 * x for x in wilson_ci(em_n, n)],
            "token_f1": float(df["token_f1"].mean()),
            "token_f1_bootstrap95_ci": f1_ci["bootstrap_95_ci"],
            "exact_match_max_pct": 100 * df["exact_match_max"].mean(),
            "token_f1_max": float(df["token_f1_max"].mean()),
            "mean_input_tokens": float(df["input_tokens"].mean()),
            "mean_inference_seconds_gpu": float(df["inference_seconds_gpu"].mean()),
            "median_inference_seconds_gpu": float(df["inference_seconds_gpu"].median()),
        }
        summary["conditions"][cond] = entry
        rows.append({"condition": cond, **entry,
                     "exact_match_wilson95_pct": json.dumps(entry["exact_match_wilson95_pct"]),
                     "token_f1_bootstrap95_ci": json.dumps(entry["token_f1_bootstrap95_ci"])})

    # Hit/miss + verbatim-answer splits (SciQ reader fairness diagnostics)
    splits = {}
    for cond in ("sciq_smollm_minilm_top1", "sciq_extractive_minilm_top1"):
        if cond in frames:
            df = frames[cond]
            splits[f"{cond}_by_minilm_top1"] = {
                "hit_top1": _split(df, df["minilm_hit_top1"] == 1),
                "miss_top1": _split(df, df["minilm_hit_top1"] == 0)}
            splits[f"{cond}_by_answer_verbatim_in_support"] = {
                "verbatim": _split(df, df["gold_answer_in_support"] == 1),
                "not_verbatim": _split(df, df["gold_answer_in_support"] == 0)}
    if "squad_qwen_minilm_top1" in frames:
        df = frames["squad_qwen_minilm_top1"]
        splits["squad_qwen_minilm_top1_by_minilm_top1"] = {
            "hit_top1": _split(df, df["minilm_hit_top1"] == 1),
            "miss_top1": _split(df, df["minilm_hit_top1"] == 0)}
    if splits:
        summary["splits"] = splits

    # Pre-specified primary contrasts (reference -> other); Holm within family
    primary_defs = [
        ("sciq_extractive_vs_smollm_minilm_top1",
         "sciq_smollm_minilm_top1", "sciq_extractive_minilm_top1"),
        ("sciq_smollm_gold_vs_minilm_top1",
         "sciq_smollm_minilm_top1", "sciq_smollm_gold_support"),
        ("sciq_smollm_minilm_top1_vs_no_rag",
         "sciq_smollm_no_rag", "sciq_smollm_minilm_top1"),
        ("squad_qwen_gold_vs_minilm_top1",
         "squad_qwen_minilm_top1", "squad_qwen_gold_passage"),
    ]
    primary, pvals = {}, {}
    for name, ref_cond, other_cond in primary_defs:
        if ref_cond in frames and other_cond in frames:
            primary[name] = {"reference": ref_cond, "other": other_cond,
                             **_paired(frames[ref_cond], frames[other_cond])}
            if "mcnemar_em" in primary[name]:
                pvals[name] = primary[name]["mcnemar_em"]["exact_two_sided_p"]
    # External SmolLM2 baselines from experiment 1
    external = {}
    for label, explicit, filename, other_cond in [
            ("squad_qwen_vs_smollm_minilm_top1", smollm_top1_csv,
             "per_question_minilm_top1.csv", "squad_qwen_minilm_top1"),
            ("squad_qwen_vs_smollm_gold_passage", smollm_gold_csv,
             "per_question_gold_passage.csv", "squad_qwen_gold_passage")]:
        path = find_external(out_dir, explicit, filename)
        if path is None:
            external[label] = {"status": "baseline_csv_not_found",
                               "note": f"{filename} not in output dir or its parent; "
                                       "paired test vs SmolLM2 cannot be computed "
                                       "until that file is available."}
        elif other_cond in frames:
            ref = pd.read_csv(path, dtype={"question_id": str})
            external[label] = {"status": "ok", "baseline_csv": str(path),
                               "reference": f"experiment1 {filename}",
                               "other": other_cond,
                               **_paired(ref, frames[other_cond])}
            if "mcnemar_em" in external[label]:
                pvals[label] = external[label]["mcnemar_em"]["exact_two_sided_p"]
        else:
            external[label] = {"status": "qwen_condition_not_run_yet",
                               "baseline_csv": str(path)}
    adjusted = holm_adjust(pvals) if pvals else {}
    for name, adj in adjusted.items():
        target = primary.get(name) or external.get(name)
        if target and "mcnemar_em" in target:
            target["mcnemar_em"]["holm_adjusted_p"] = adj
    summary["primary_contrasts"] = primary
    summary["paired_vs_experiment1_smollm"] = external
    summary["holm_family"] = ("primary contrasts computed in this summary: "
                              + ", ".join(sorted(pvals)) if pvals else
                              "no primary contrast computable yet")

    if frames:
        pd.concat(frames.values(), ignore_index=True).to_csv(
            out_dir / "per_question_all_conditions.csv", index=False)
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2),
                                         encoding="utf-8")
    log("Summary written: summary.json" + (
        " / summary.csv / per_question_all_conditions.csv" if frames
        else " (no condition CSVs yet)"))
    for cond, e in summary["conditions"].items():
        log(f"  {cond}: EM {e['exact_match_pct']:.1f}%  F1 {e['token_f1']:.4f}  "
            f"(n={e['n_questions']}, GPU quality only)")
    return summary


# --------------------------------------------------------------------------
# Self-test (synthetic, no downloads, no models)
# --------------------------------------------------------------------------
def self_test() -> None:
    # Metrics / Wilson / McNemar vs experiment-1/2 audit values
    assert exact_match("The Nile", "Nile") == 1
    assert token_f1("Nile", "Nile") == 1.0
    assert abs(token_f1("Nile River", "Nile") - 2 / 3) < 1e-9
    lo, hi = wilson_ci(186, 500)
    assert abs(lo - 0.331) < 0.002 and abs(hi - 0.415) < 0.002, (lo, hi)
    mc = mcnemar_exact([1] * 163 + [0] * 4 + [1] * 23 + [0] * 310,
                       [0] * 163 + [1] * 4 + [1] * 23 + [0] * 310)
    assert mc["reference_only_correct"] == 163 and mc["other_only_correct"] == 4
    assert abs(mc["exact_two_sided_p"] - 3.4e-43) / 3.4e-43 < 0.05, mc
    # Holm: hand-checked
    adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 \
        and abs(adj["b"] - 0.06) < 1e-12, adj
    # Bootstrap determinism + sign
    d = paired_bootstrap_diff([0.0] * 100, [1.0] * 100)
    assert d["mean_diff_other_minus_reference"] == 1.0
    assert d["bootstrap_95_ci"] == [1.0, 1.0]
    # RRF hand-checked (experiment 2)
    fused = rrf_order(np.array([0, 1, 2, 3]), np.array([1, 3, 0, 2]), k=60)
    assert list(fused) == [1, 0, 3, 2], list(fused)
    # Span selection respects mask + max length
    i, j, sc = best_span([0, 5, 0, 0], [0, 0, 4, 9],
                         [True, True, True, False], max_answer_tokens=30)
    assert (i, j) == (1, 2) and sc == 9.0, (i, j, sc)
    # Prompts
    assert "shortest answer phrase" in build_rag_prompt("Q?", "CTX")
    assert "Context:" not in build_baseline_prompt("Q?")

    # Synthetic SciQ: empty-support filtering, sampling, dedup, chunking,
    # gold-doc retrieval, verbatim flag. 600 rows, 50 empty support,
    # some duplicate supports, one long support that must split.
    rows = []
    for k in range(600):
        support = (f"Photosynthesis topic {k} explains process {k} in plants. "
                   f"The key term is term{k}.") if k % 12 else ""
        rows.append({"question": f"What is the key term for topic {k}?",
                     "correct_answer": f"term{k}",
                     "distractor1": "x", "distractor2": "y", "distractor3": "z",
                     "support": support})
    rows[1]["support"] = rows[2]["support"]  # exact duplicate support
    rows[3]["support"] = ("Long support. " * 200) + "The key term is term3."
    rows[4]["correct_answer"] = "not in the support at all"
    df = pd.DataFrame(rows)
    df["source_index"] = range(len(df))
    ev, documents, chunks_df, info = build_sciq_sample(df)
    assert info["rows_dropped_empty"] == 50, info
    assert len(ev) == 500 and ev["id"].is_unique
    assert all(ev["context"].str.strip().str.len() > 0)
    assert len(documents) <= 500 and len(chunks_df) >= len(documents)
    assert (chunks_df["text"].str.len() <= CHUNK_SIZE).all()
    # Deterministic re-sample
    ev2, _, _, _ = build_sciq_sample(df)
    assert list(ev["id"]) == list(ev2["id"])
    # BM25 retrieval on synthetic corpus runs and ranks are sane
    retrieval, metrics = compute_retrieval(ev, chunks_df, minilm_ord=None)
    assert metrics["bm25_1024"]["recall_at_10"] >= metrics["bm25_1024"]["recall_at_1"]
    assert retrieval_paired(retrieval) == {"status": "minilm_skipped"}
    # Contexts: gold = whole support, no_rag = empty
    contexts = build_contexts(ev, documents, chunks_df, retrieval)
    assert contexts["no_rag"][0]["text"] == ""
    assert contexts["gold_doc"][0]["text"] == ev.iloc[0]["context"]
    assert contexts["bm25_top1"][0]["n_passages"] == 1

    # Checkpoint resume + error-row retry + summary on synthetic CSVs
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        sub_ev = ev.head(6).copy()
        sub_ret = {k: (v[:6] if isinstance(v, list) else v)
                   for k, v in retrieval.items()}

        class FakeAnswerer:
            model_name = "fake"
            device = "cpu"

            def __init__(self):
                self.calls = 0

            def answer(self, question, context, prompt_kind="rag"):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("synthetic failure")
                return "termX", 0.01, 10, 1, {}

        fake = FakeAnswerer()
        ctx6 = {k: v[:6] for k, v in contexts.items()}
        run_condition("sciq_smollm_minilm_top1", "sciq", sub_ev,
                      ctx6["bm25_top1"], sub_ret, fake, "rev", out)
        # First row is an error row; resume must drop+retry it, skip other 5
        calls_before = fake.calls
        run_condition("sciq_smollm_minilm_top1", "sciq", sub_ev,
                      ctx6["bm25_top1"], sub_ret, fake, "rev", out)
        assert fake.calls == calls_before + 1, (calls_before, fake.calls)
        done = pd.read_csv(out / "per_question_sciq_smollm_minilm_top1.csv",
                           dtype={"question_id": str})
        assert len(done) == 6 and done["question_id"].is_unique
        assert not done["prediction"].astype(str).str.startswith(ERROR_PREFIX).any()
        summary = build_summary(out, DEFAULT_CONDITIONS)
        assert summary["conditions"]["sciq_smollm_minilm_top1"]["n_questions"] == 6
        assert summary["paired_vs_experiment1_smollm"][
            "squad_qwen_vs_smollm_minilm_top1"]["status"] == "baseline_csv_not_found"
    print("SELF-TEST PASSED: metrics, Wilson, McNemar, Holm, bootstrap, RRF, "
          "span selection, prompts, synthetic SciQ filter/sample/dedup/chunk/"
          "BM25/contexts, checkpoint resume + error retry, summary")


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",
                    default=os.environ.get(
                        "TINYRAG_OUTPUT_DIR",
                        "/content/tinyrag_experiment3_lane1_lane2_outputs"),
                    help="Where CSVs/JSON are written (Drive experiment3 folder)")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                    help="Comma-separated subset of: " + ",".join(ALL_CONDITIONS))
    ap.add_argument("--include-sciq-bm25-hybrid-generative", action="store_true",
                    help="Also run SmolLM2 on SciQ BM25/hybrid top-1 (+1000 gens)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Smoke test: only first N questions per condition "
                         "(checkpoints are kept; a later full run resumes)")
    ap.add_argument("--squad-json", default=None, help="Local dev-v1.1.json path")
    ap.add_argument("--sciq-jsonl", default=None,
                    help="Local SciQ validation JSONL instead of HF download")
    ap.add_argument("--squad-smollm-top1-csv", default=None,
                    help="Experiment-1 per_question_minilm_top1.csv")
    ap.add_argument("--squad-smollm-gold-csv", default=None,
                    help="Experiment-1 per_question_gold_passage.csv")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="Samples + retrieval metrics only; no inference")
    ap.add_argument("--skip-minilm", action="store_true",
                    help="BM25 only (local CPU validation)")
    ap.add_argument("--summary-only", action="store_true",
                    help="Rebuild summary from existing CSVs + retrieval_metrics.json")
    ap.add_argument("--allow-revision-change", action="store_true",
                    help="Resume even if resolved HF revisions differ from "
                         "the existing run_metadata.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if args.include_sciq_bm25_hybrid_generative:
        for c in OPTIONAL_CONDITIONS:
            if c not in conditions:
                conditions.append(c)
    unknown = set(conditions) - set(ALL_CONDITIONS)
    if unknown:
        ap.error(f"Unknown conditions: {unknown}")
    if args.skip_minilm and not args.retrieval_only:
        ap.error("--skip-minilm is only for --retrieval-only validation; "
                 "end-to-end conditions need MiniLM rankings")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output dir: {out_dir}")
    log("HARDWARE: inference on GPU (Colab T4). Timings are GPU seconds, "
        "never CPU latency/memory. Quality evidence only.")
    log(f"Conditions: {conditions}")

    if args.summary_only:
        retrieval_info = None
        rp = out_dir / "retrieval_metrics.json"
        if rp.exists():
            retrieval_info = json.loads(rp.read_text(encoding="utf-8"))
        build_summary(out_dir, conditions, retrieval_info,
                      args.squad_smollm_top1_csv, args.squad_smollm_gold_csv)
        return 0

    needed_answerers = {CONDITION_SPEC[c][1] for c in conditions}
    # Resolve + pin revisions up front (skipped only for offline local checks)
    revisions = {"sciq_dataset": None, "retriever": None,
                 "smollm": None, "qwen": None, "extractive": None}
    offline_local = args.skip_minilm and args.sciq_jsonl
    if not offline_local:
        if not args.sciq_jsonl:
            revisions["sciq_dataset"] = resolve_dataset_revision(SCIQ_DATASET)
        if not args.skip_minilm:
            revisions["retriever"] = resolve_model_revision(RETRIEVER_NAME)
        if not args.retrieval_only:
            for key in sorted(needed_answerers):
                revisions[key] = resolve_model_revision(ANSWERER_MODELS[key])
        log(f"Pinned revisions: { {k: (v[:12] if v else None) for k, v in revisions.items()} }")
    else:
        log("Offline local retrieval check: revisions not resolved (recorded null)")

    meta_path = out_dir / "run_metadata.json"
    if meta_path.exists() and not args.allow_revision_change:
        old = json.loads(meta_path.read_text(encoding="utf-8")).get("revisions", {})
        clashes = {k: (old.get(k), v) for k, v in revisions.items()
                   if v and old.get(k) and old[k] != v}
        if clashes:
            raise RuntimeError(
                f"Resolved revisions differ from existing run_metadata.json: "
                f"{clashes}. Refusing to mix revisions in one output dir; "
                "use a fresh --output-dir or --allow-revision-change.")

    # --- Samples -----------------------------------------------------------
    sciq_df, sciq_provenance = load_sciq(revisions["sciq_dataset"],
                                         Path(args.sciq_jsonl) if args.sciq_jsonl else None)
    sciq_ev, sciq_docs, sciq_chunks, sciq_info = build_sciq_sample(sciq_df)
    squad_df = load_squad(Path(args.squad_json) if args.squad_json else None, out_dir)
    squad_ev, squad_docs, squad_chunks = build_squad_sample(squad_df)
    sciq_ev[["id", "source_index", "doc_id", "gold_answer_in_support"]].rename(
        columns={"id": "question_id"}).to_csv(out_dir / "sciq_sample_ids.csv",
                                             index=False)
    squad_ev[["id", "title", "doc_id"]].rename(
        columns={"id": "question_id"}).to_csv(out_dir / "squad_sample_ids.csv",
                                             index=False)
    datasets = {
        "sciq": (sciq_ev, sciq_docs, sciq_chunks),
        "squad": (squad_ev, squad_docs, squad_chunks),
    }

    # --- Retrieval ---------------------------------------------------------
    device = "cpu"
    minilm_orders = {"sciq": None, "squad": None}
    if args.skip_minilm:
        log("MiniLM skipped (--skip-minilm): minilm/hybrid ranks will be -1")
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not args.retrieval_only:
            log("WARNING: no CUDA GPU found. Inference would run on CPU and be "
                "very slow; in Colab set Runtime > Change runtime type > T4 GPU.")
        log(f"MiniLM rankings on {device} for SciQ + SQuAD...")
        minilm_orders = minilm_orders_multi(
            {name: (ev["question"], list(chunks["text"]))
             for name, (ev, _, chunks) in datasets.items()},
            revisions["retriever"], device)

    retrieval, retrieval_metrics = {}, {}
    for name, (ev, docs, chunks) in datasets.items():
        retrieval[name], retrieval_metrics[name] = compute_retrieval(
            ev, chunks, minilm_orders[name])
        log(f"{name} retrieval: {retrieval_metrics[name]}")
        pd.DataFrame({
            "question_id": ev["id"], "doc_id": ev["doc_id"],
            "gold_chunk_ids": [json.dumps(sorted(g)) for g in ev["gold_chunk_ids"]],
            "minilm_gold_rank": retrieval[name]["minilm_rank"],
            "minilm_top1_chunk_id": [int(o[0]) if retrieval[name]["minilm_orders"]
                                     else -1
                                     for o in (retrieval[name]["minilm_orders"]
                                               or [[]] * len(ev))],
            "bm25_gold_rank": retrieval[name]["bm25_rank"],
            "bm25_top1_chunk_id": [int(o[0]) for o in retrieval[name]["bm25_orders"]],
            "hybrid_gold_rank": retrieval[name]["hybrid_rank"],
            "hybrid_top1_chunk_id": [int(o[0]) if retrieval[name]["hybrid_orders"]
                                     else -1
                                     for o in (retrieval[name]["hybrid_orders"]
                                               or [[]] * len(ev))],
        }).to_csv(out_dir / f"{name}_retrieval_per_question.csv", index=False)

    retrieval_info = {
        "sciq": retrieval_metrics["sciq"],
        "squad": retrieval_metrics["squad"],
        "sciq_paired": retrieval_paired(retrieval["sciq"]),
        "gold_definition": {
            "sciq": "first retrieved chunk belonging to the question's own "
                    "support document (answers need not be verbatim spans)",
            "squad": "first retrieved chunk containing the gold answer span "
                     "(experiment-1/2 definition)"},
    }
    (out_dir / "retrieval_metrics.json").write_text(
        json.dumps(retrieval_info, indent=2), encoding="utf-8")

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "GPU (Colab T4) for inference; timings labelled _gpu, "
                    "not CPU latency/memory; quality evidence only",
        "device": device,
        "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__,
        "config": {"seed": SEED, "eval_size": EVAL_SIZE,
                   "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
                   "rrf_k": RRF_K, "max_new_tokens": MAX_NEW_TOKENS,
                   "decoding": "greedy, num_beams=1, batch 1",
                   "generator_dtype": "float32 (both generators)",
                   "chat_template": "each generator's native template",
                   "retriever": RETRIEVER_NAME,
                   "smollm": SMOLLM_NAME, "qwen": QWEN_NAME,
                   "extractive_reader": READER_NAME,
                   "reader_note": "Fine-tuned on SQuAD v2 train, not SciQ; "
                                  "best non-empty span <=30 tokens always returned",
                   "sciq_dataset": SCIQ_DATASET, "sciq_split": SCIQ_SPLIT,
                   "conditions": conditions, "limit": args.limit},
        "sciq_provenance": sciq_provenance,
        "sciq_sample": sciq_info,
        "squad_sample_check": SQUAD_EXPECTED,
        "retrieval": retrieval_metrics,
        "revisions": revisions,
    }
    try:
        import torch
        metadata["torch"] = torch.__version__
        metadata["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            metadata["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        metadata["torch"] = None
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if args.retrieval_only:
        build_summary(out_dir, conditions, retrieval_info,
                      args.squad_smollm_top1_csv, args.squad_smollm_gold_csv)
        log("Retrieval-only mode: done. No inference run.")
        return 0

    contexts = {name: build_contexts(ev, docs, chunks, retrieval[name])
                for name, (ev, docs, chunks) in datasets.items()}

    # Load each answerer once, run its conditions, free before the next
    for answerer_key in ("smollm", "qwen", "extractive"):
        conds = [c for c in conditions if CONDITION_SPEC[c][1] == answerer_key]
        if not conds:
            continue
        if answerer_key == "extractive":
            answerer = ExtractiveReader(revisions["extractive"], device)
        else:
            answerer = Generator(ANSWERER_MODELS[answerer_key],
                                 revisions[answerer_key], device)
        metadata.setdefault("chat_template_present", {})[answerer_key] = (
            getattr(answerer, "has_chat_template", None))
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for cond in conds:
            dataset_name, _, context_kind = CONDITION_SPEC[cond]
            ev = datasets[dataset_name][0]
            run_condition(cond, dataset_name, ev,
                          contexts[dataset_name][context_kind],
                          retrieval[dataset_name], answerer,
                          revisions[answerer_key], out_dir, limit=args.limit)
            build_summary(out_dir, conditions, retrieval_info,
                          args.squad_smollm_top1_csv, args.squad_smollm_gold_csv)
        answerer.free()
        del answerer

    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log("ALL CONDITIONS DONE (GPU run). Outputs in: " + str(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
