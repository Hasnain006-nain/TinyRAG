#!/usr/bin/env python3
"""
TinyRAG experiment 2 (Colab T4 GPU run): top-k, hybrid retrieval, extractive reader.

IMPORTANT HARDWARE LABELLING
----------------------------
Generation and extractive inference run on a Colab T4 **GPU**. Every timing
recorded is GPU timing (column ``inference_seconds_gpu``) and must never be
reported as CPU latency or CPU memory. This produces *answer-quality*
evidence only. CPU latency / peak-memory claims still require a CPU run.

Conditions (same seed-42 sample, same RAG prompt, greedy decoding, FP32
SmolLM2-1.7B-Instruct for the generative conditions, exactly as experiment 1):
  1. minilm_top3       MiniLM top-3 chunks concatenated into the prompt
  2. minilm_top5       MiniLM top-5 chunks concatenated into the prompt
  3. hybrid_rrf_top1   BM25 + MiniLM reciprocal-rank fusion (k=60), top-1 chunk
  4. extractive_reader small extractive QA reader on the MiniLM top-1 chunk
  5. extractive_gold   same extractive reader on the whole gold passage

Extractive reader: deepset/minilm-uncased-squad2 (MiniLM backbone fine-tuned
for span extraction on SQuAD v2 train; SQuAD dev is held out from that
training). It is a *supervised* reader, unlike the zero-shot generator; that
asymmetry must be stated wherever the comparison is reported. The best
non-empty span (<=30 tokens) is always returned, even though the SQuAD v2
model can also predict "unanswerable" -- every question here is answerable.

Baseline comparison: paired exact McNemar + paired-bootstrap F1 difference
for every condition vs experiment 1's ``minilm_top1`` per-question CSV
(searched in the output dir and its parent, or given via --baseline-csv).
If that file is absent, the summary says so explicitly instead of inventing
a comparison.

Data: exact seed-42 sample of 500 SQuAD dev-v1.1 validation questions /
447 unique contexts / 529 chunks at 1024 chars, 128 overlap. The script
asserts these counts and stops if the sample does not reproduce. HF revision
hashes for retriever, generator and reader are resolved, pinned for the run,
and recorded in run_metadata.json.

Outputs (per-condition CSVs appended question-by-question; re-running
resumes and skips finished question ids):
  per_question_<condition>.csv   one row per question per condition
  per_question_all_conditions.csv
  retrieval_per_question.csv     MiniLM/BM25/hybrid gold ranks + top-k ids
  sample_ids.csv
  summary.csv / summary.json     EM/F1 + Wilson CIs, mean prompt tokens,
                                 retrieval metrics (incl. hybrid), hit/miss
                                 splits, paired tests vs minilm_top1 baseline
  run_metadata.json

Usage (Colab):  python tinyrag_experiment2.py --output-dir <dir>
Local checks:   python tinyrag_experiment2.py --self-test
                python tinyrag_experiment2.py --retrieval-only --skip-minilm \
                    --squad-json dev-v1.1.json --output-dir /tmp/out2
"""

from __future__ import annotations

import argparse
import csv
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
# Config (identical to experiment 1 where it matters)
# --------------------------------------------------------------------------
SEED = 42
EVAL_SIZE = 500
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128
MAX_NEW_TOKENS = 32
RRF_K = 60
GENERATOR_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
RETRIEVER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
READER_NAME = "deepset/minilm-uncased-squad2"
READER_MAX_LEN = 512
READER_STRIDE = 128
READER_MAX_ANSWER_TOKENS = 30
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
CONDITIONS = ["minilm_top3", "minilm_top5", "hybrid_rrf_top1",
              "extractive_reader", "extractive_gold"]
GENERATIVE = {"minilm_top3", "minilm_top5", "hybrid_rrf_top1"}
EXPECTED = {"questions": 500, "contexts": 447, "chunks_1024": 529}
PASSAGE_SEPARATOR = "\n\n"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Data: SQuAD dev-v1.1 + exact seed-42 sample (same code as experiment 1)
# --------------------------------------------------------------------------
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
                    "id": qa["id"],
                    "title": article["title"],
                    "question": qa["question"],
                    "context": para["context"],
                    "answer": qa["answers"][0]["text"],
                    "answer_start": qa["answers"][0]["answer_start"],
                    "all_answers": [a["text"] for a in qa["answers"]],
                })
    return pd.DataFrame(rows)


def build_sample(df: pd.DataFrame):
    ev = df.sample(n=EVAL_SIZE, random_state=SEED).reset_index(drop=True)
    documents = (ev[["title", "context"]]
                 .drop_duplicates(subset=["context"])
                 .reset_index(drop=True))
    documents.insert(0, "doc_id", range(len(documents)))
    ctx_to_doc = dict(zip(documents["context"], documents["doc_id"]))
    ev["doc_id"] = ev["context"].map(ctx_to_doc).astype(int)
    ev["answer_end"] = ev["answer_start"] + ev["answer"].str.len()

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
    chunks_df = pd.DataFrame(chunks)

    got = {"questions": len(ev), "contexts": len(documents),
           "chunks_1024": len(chunks_df)}
    if got != EXPECTED:
        raise RuntimeError(
            f"Seed-42 sample did NOT reproduce: got {got}, expected {EXPECTED}. "
            "Stopping rather than running on a different sample.")
    log(f"Sample reproduced exactly: {got}")

    by_doc = defaultdict(list)
    for c in chunks_df.itertuples():
        by_doc[c.doc_id].append(c)
    gold_chunk_ids = []
    for q in ev.itertuples():
        gold_chunk_ids.append({c.chunk_id for c in by_doc[q.doc_id]
                               if c.start <= q.answer_start and c.end >= q.answer_end})
    ev["gold_chunk_ids"] = gold_chunk_ids
    if not all(gold_chunk_ids):
        raise RuntimeError("Some questions have no gold chunk; sample mismatch.")
    return ev, documents, chunks_df


# --------------------------------------------------------------------------
# Retrieval: full rankings from BM25 and MiniLM, RRF fusion
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def bm25_orders(questions, chunk_texts):
    """Okapi BM25 k1=1.5, b=0.75 (audit/experiment-1 formula).
    Returns list of full chunk-id rankings (best first), one per question."""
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


def resolve_revision(repo_id: str) -> str:
    from huggingface_hub import HfApi
    sha = HfApi().model_info(repo_id).sha
    if not sha:
        raise RuntimeError(f"Could not resolve revision for {repo_id}")
    return sha


def minilm_orders(questions, chunk_texts, revision, device):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(RETRIEVER_NAME, revision=revision, device=device)
    chunk_emb = model.encode(chunk_texts, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    q_emb = model.encode(list(questions), normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False)
    scores = q_emb @ chunk_emb.T
    orders = [np.argsort(-scores[qi], kind="stable") for qi in range(len(questions))]
    del model
    return orders


def rrf_order(order_a, order_b, k: int = RRF_K):
    """Reciprocal rank fusion of two full rankings (chunk ids, best first).
    score(c) = 1/(k + rank_a(c)) + 1/(k + rank_b(c)), ranks 1-based.
    Ties keep the lower chunk id first (stable sort)."""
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


def concat_passages(texts) -> str:
    """Top-k prompt context: passages in rank order, clearly separated."""
    return PASSAGE_SEPARATOR.join(
        f"[Passage {i + 1}]\n{t}" for i, t in enumerate(texts))


# --------------------------------------------------------------------------
# Metrics + statistics (identical to experiment 1)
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
    """Exact two-sided McNemar for paired EM arrays a (reference) vs b."""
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


def paired_bootstrap_f1_diff(f1_a, f1_b, n_boot=10000, seed=SEED) -> dict:
    a, b = np.asarray(f1_a, dtype=float), np.asarray(f1_b, dtype=float)
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {"mean_f1_diff_other_minus_reference": float(diffs.mean()),
            "bootstrap_95_ci": [float(np.percentile(means, 2.5)),
                                float(np.percentile(means, 97.5))],
            "n_bootstrap": n_boot, "seed": seed}


# --------------------------------------------------------------------------
# Prompt (verbatim experiment-1 / repo RAG prompt; only the context changes)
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


# --------------------------------------------------------------------------
# Answerers (GPU): generative SmolLM2 and extractive reader
# --------------------------------------------------------------------------
class Generator:
    """Same loading/decoding as experiment 1: FP32, greedy, 32 tokens."""

    def __init__(self, revision, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.revision = revision
        log(f"Loading {GENERATOR_NAME} @ {revision[:12]}... FP32 on {device} (GPU)")
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATOR_NAME, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            GENERATOR_NAME, revision=revision,
            dtype=torch.float32, low_cpu_mem_usage=True)
        self.model.to(device)
        self.model.eval()

    def answer(self, question, context):
        torch, tok = self.torch, self.tokenizer
        prompt = build_rag_prompt(question, context)
        if getattr(tok, "chat_template", None):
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
    """Best non-empty span (i<=j, length<=max) over valid context tokens.
    Pure numpy; unit-tested in --self-test. Returns (i, j, score)."""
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
    """Span-extraction QA with sliding windows over long contexts.
    Always returns the best non-empty span (all questions are answerable)."""

    def __init__(self, revision, device):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.torch = torch
        self.device = device
        self.revision = revision
        log(f"Loading extractive reader {READER_NAME} @ {revision[:12]}... on {device} (GPU)")
        self.tokenizer = AutoTokenizer.from_pretrained(READER_NAME, revision=revision)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            READER_NAME, revision=revision)
        self.model.to(device)
        self.model.eval()

    def answer(self, question, context):
        torch, tok = self.torch, self.tokenizer
        enc = tok(question, context, truncation="only_second",
                  max_length=READER_MAX_LEN, stride=READER_STRIDE,
                  return_overflowing_tokens=True, return_offsets_mapping=True,
                  padding=False)
        n_windows = len(enc["input_ids"])
        total_tokens = int(sum(len(x) for x in enc["input_ids"]))
        best = None  # (score, char_start, char_end, span_token_len)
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


# --------------------------------------------------------------------------
# Per-condition checkpointed run
# --------------------------------------------------------------------------
ROW_FIELDS = [
    "question_id", "condition", "question", "gold_answer_first", "gold_answers_all",
    "prediction", "exact_match", "token_f1", "exact_match_max", "token_f1_max",
    "n_passages", "context_doc_ids", "context_chunk_ids", "context_text",
    "minilm_gold_rank", "minilm_hit_top1", "minilm_hit_top5",
    "bm25_gold_rank", "bm25_hit_top1", "bm25_hit_top5",
    "hybrid_gold_rank", "hybrid_hit_top1", "hybrid_hit_top5",
    "answerer", "inference_seconds_gpu", "input_tokens", "output_tokens",
    "span_start_char", "span_end_char", "span_score", "reader_windows",
    "device", "model_revision",
]


def run_condition(condition, ev, contexts, retrieval, answerer, answerer_name,
                  revision, out_dir, limit=None):
    """contexts: per question dict(n_passages, doc_ids, chunk_ids, text).
    Appends one CSV row per question; skips question ids already present."""
    path = out_dir / f"per_question_{condition}.csv"
    done = set()
    if path.exists() and path.stat().st_size > 0:
        done = set(pd.read_csv(path, dtype={"question_id": str})["question_id"].astype(str))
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
                    q.question, ctx["text"])
            except Exception as exc:
                answer, seconds, in_tok, out_tok, extra = (
                    f"[INFERENCE_ERROR: {exc}]", float("nan"), -1, -1, {})
            scores = score_prediction(answer, q.answer, q.all_answers)
            writer.writerow({
                "question_id": q.id, "condition": condition, "question": q.question,
                "gold_answer_first": q.answer,
                "gold_answers_all": json.dumps(q.all_answers),
                "prediction": answer, **scores,
                "n_passages": ctx["n_passages"],
                "context_doc_ids": json.dumps(ctx["doc_ids"]),
                "context_chunk_ids": json.dumps(ctx["chunk_ids"]),
                "context_text": ctx["text"],
                "minilm_gold_rank": retrieval["minilm_rank"][i],
                "minilm_hit_top1": int(0 < retrieval["minilm_rank"][i] <= 1),
                "minilm_hit_top5": int(0 < retrieval["minilm_rank"][i] <= 5),
                "bm25_gold_rank": retrieval["bm25_rank"][i],
                "bm25_hit_top1": int(retrieval["bm25_rank"][i] <= 1),
                "bm25_hit_top5": int(retrieval["bm25_rank"][i] <= 5),
                "hybrid_gold_rank": retrieval["hybrid_rank"][i],
                "hybrid_hit_top1": int(0 < retrieval["hybrid_rank"][i] <= 1),
                "hybrid_hit_top5": int(0 < retrieval["hybrid_rank"][i] <= 5),
                "answerer": answerer_name,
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


# --------------------------------------------------------------------------
# Summary (incl. paired tests vs experiment-1 minilm_top1 baseline)
# --------------------------------------------------------------------------
def find_baseline(out_dir: Path, explicit: str | None):
    candidates = ([Path(explicit)] if explicit else
                  [out_dir / "per_question_minilm_top1.csv",
                   out_dir.parent / "per_question_minilm_top1.csv"])
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c
    return None


def _split(df, mask):
    sub = df[mask]
    return {"n_questions": int(len(sub)),
            "exact_match_pct": 100 * sub["exact_match"].mean() if len(sub) else None,
            "exact_match_wilson95_pct": (
                [100 * x for x in wilson_ci(int(sub["exact_match"].sum()), len(sub))]
                if len(sub) else None),
            "token_f1": float(sub["token_f1"].mean()) if len(sub) else None}


def build_summary(out_dir, conditions, baseline_csv=None, retrieval_metrics=None):
    frames = {}
    for cond in conditions:
        p = out_dir / f"per_question_{cond}.csv"
        if p.exists() and p.stat().st_size > 0:
            frames[cond] = pd.read_csv(p, dtype={"question_id": str})
    if not frames:
        log("No per-condition files found; summary skipped")
        return None

    summary = {"hardware_note": "Inference ran on GPU (Colab T4). "
                                "inference_seconds_gpu is GPU time, never CPU latency.",
               "reader_note": f"Extractive reader {READER_NAME} is fine-tuned on "
                              "SQuAD v2 train (supervised); the generator is "
                              "zero-shot. State this asymmetry when reporting.",
               "conditions": {}}
    if retrieval_metrics:
        summary["retrieval"] = retrieval_metrics
    rows = []
    for cond, df in frames.items():
        em_n, n = int(df["exact_match"].sum()), len(df)
        entry = {
            "n_questions": n,
            "exact_match_pct": 100 * df["exact_match"].mean(),
            "exact_match_wilson95_pct": [100 * x for x in wilson_ci(em_n, n)],
            "token_f1": float(df["token_f1"].mean()),
            "exact_match_max_pct": 100 * df["exact_match_max"].mean(),
            "token_f1_max": float(df["token_f1_max"].mean()),
            "mean_input_tokens": float(df["input_tokens"].mean()),
            "mean_inference_seconds_gpu": float(df["inference_seconds_gpu"].mean()),
            "median_inference_seconds_gpu": float(df["inference_seconds_gpu"].median()),
        }
        summary["conditions"][cond] = entry
        rows.append({"condition": cond, **entry,
                     "exact_match_wilson95_pct": json.dumps(entry["exact_match_wilson95_pct"])})

    # Hit/miss splits where the retrieval flag is meaningful
    splits = {}
    if "extractive_reader" in frames:
        df = frames["extractive_reader"]
        splits["extractive_reader_by_minilm_top1"] = {
            "hit_top1": _split(df, df["minilm_hit_top1"] == 1),
            "miss_top1": _split(df, df["minilm_hit_top1"] == 0)}
    if "hybrid_rrf_top1" in frames:
        df = frames["hybrid_rrf_top1"]
        splits["hybrid_rrf_top1_by_hybrid_top1"] = {
            "hit_top1": _split(df, df["hybrid_hit_top1"] == 1),
            "miss_top1": _split(df, df["hybrid_hit_top1"] == 0)}
    if "minilm_top5" in frames:
        df = frames["minilm_top5"]
        splits["minilm_top5_by_gold_in_top5"] = {
            "hit_top5": _split(df, df["minilm_hit_top5"] == 1),
            "miss_top5": _split(df, df["minilm_hit_top5"] == 0)}
    if splits:
        summary["hit_miss_splits"] = splits

    # Paired tests vs experiment-1 minilm_top1 baseline values
    base_path = find_baseline(out_dir, baseline_csv)
    if base_path is None:
        summary["paired_vs_minilm_top1_baseline"] = {
            "status": "baseline_csv_not_found",
            "note": "per_question_minilm_top1.csv from experiment 1 was not in "
                    "the output dir or its parent; paired McNemar vs minilm_top1 "
                    "cannot be computed until that file is available."}
        log("WARNING: experiment-1 minilm_top1 baseline CSV not found; "
            "paired tests vs baseline skipped (recorded in summary.json)")
    else:
        ref = pd.read_csv(base_path, dtype={"question_id": str})
        ref = ref.set_index("question_id").sort_index()
        paired = {"status": "ok", "baseline_csv": str(base_path),
                  "baseline_n": int(len(ref)),
                  "baseline_exact_match_pct": 100 * float(ref["exact_match"].mean()),
                  "baseline_token_f1": float(ref["token_f1"].mean()),
                  "conditions": {}}
        for cond, other in frames.items():
            o = other.set_index("question_id").sort_index()
            common = ref.index.intersection(o.index)
            paired["conditions"][cond] = {
                "n_paired": int(len(common)),
                "mcnemar_em_vs_minilm_top1": mcnemar_exact(
                    ref.loc[common, "exact_match"], o.loc[common, "exact_match"]),
                "f1_diff_vs_minilm_top1": paired_bootstrap_f1_diff(
                    ref.loc[common, "token_f1"], o.loc[common, "token_f1"]),
            }
        summary["paired_vs_minilm_top1_baseline"] = paired

    combined = pd.concat(frames.values(), ignore_index=True)
    combined.to_csv(out_dir / "per_question_all_conditions.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("Summary written: summary.csv / summary.json / per_question_all_conditions.csv")
    for cond, e in summary["conditions"].items():
        log(f"  {cond}: EM {e['exact_match_pct']:.1f}%  F1 {e['token_f1']:.4f}  "
            f"mean input tokens {e['mean_input_tokens']:.0f} (n={e['n_questions']}, GPU)")
    return summary


# --------------------------------------------------------------------------
# Self-test (no downloads, no models)
# --------------------------------------------------------------------------
def self_test() -> None:
    assert exact_match("The Nile", "Nile") == 1
    assert token_f1("Nile", "Nile") == 1.0
    assert abs(token_f1("Nile River", "Nile") - 2 / 3) < 1e-9
    lo, hi = wilson_ci(186, 500)
    assert abs(lo - 0.331) < 0.002 and abs(hi - 0.415) < 0.002, (lo, hi)
    mc = mcnemar_exact([1] * 163 + [0] * 4 + [1] * 23 + [0] * 310,
                       [0] * 163 + [1] * 4 + [1] * 23 + [0] * 310)
    assert mc["reference_only_correct"] == 163 and mc["other_only_correct"] == 4
    assert abs(mc["exact_two_sided_p"] - 3.4e-43) / 3.4e-43 < 0.05, mc
    # RRF: chunk 1 is rank2+rank1 -> must beat chunk 0 (rank1+rank3) at k=60?
    # 1/62+1/61 = 0.032522 ; 1/61+1/63 = 0.032266 -> yes, chunk 1 first.
    fused = rrf_order(np.array([0, 1, 2, 3]), np.array([1, 3, 0, 2]), k=60)
    assert list(fused) == [1, 0, 3, 2], list(fused)
    # Identical rankings fuse to themselves.
    assert list(rrf_order(np.array([2, 0, 1]), np.array([2, 0, 1]))) == [2, 0, 1]
    # Concatenation format / separators
    ctx = concat_passages(["AAA", "BBB", "CCC"])
    assert ctx == "[Passage 1]\nAAA\n\n[Passage 2]\nBBB\n\n[Passage 3]\nCCC", ctx
    assert "Context:\n[Passage 1]" in build_rag_prompt("Q?", ctx)
    # Span selection: best span respects mask and max length
    i, j, sc = best_span([0, 5, 0, 0], [0, 0, 4, 9],
                         [True, True, True, False], max_answer_tokens=30)
    assert (i, j) == (1, 2) and sc == 9.0, (i, j, sc)
    i, j, _ = best_span([10, 0, 0, 0, 0], [0, 0, 0, 0, 10],
                        [True] * 5, max_answer_tokens=2)
    assert j - i + 1 <= 2, (i, j)
    print("SELF-TEST PASSED: metrics, Wilson CI, McNemar, RRF fusion, "
          "passage concatenation, span selection")


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",
                    default=os.environ.get("TINYRAG_OUTPUT_DIR",
                                           "/content/tinyrag_experiment2_outputs"),
                    help="Where CSVs/JSON are written (Drive experiment2 folder)")
    ap.add_argument("--baseline-csv", default=None,
                    help="Experiment-1 per_question_minilm_top1.csv "
                         "(default: output dir, then its parent)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS),
                    help="Comma-separated subset of: " + ",".join(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None,
                    help="Smoke test: only first N questions per condition")
    ap.add_argument("--squad-json", default=None, help="Local dev-v1.1.json path")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="Sample + retrieval (incl. hybrid RRF) only; no inference")
    ap.add_argument("--skip-minilm", action="store_true",
                    help="BM25 only (local CPU validation; hybrid unavailable)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        ap.error(f"Unknown conditions: {unknown}")
    if args.skip_minilm and not args.retrieval_only:
        ap.error("--skip-minilm is only for --retrieval-only validation; "
                 "all experiment-2 conditions need MiniLM rankings")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output dir: {out_dir}")
    log("HARDWARE: inference on GPU (Colab T4). Timings are GPU seconds, "
        "never CPU latency/memory.")

    df = load_squad(Path(args.squad_json) if args.squad_json else None, out_dir)
    log(f"SQuAD dev rows: {len(df)}, unique contexts: {df['context'].nunique()}")
    ev, documents, chunks_df = build_sample(df)
    ev[["id", "title", "doc_id"]].rename(columns={"id": "question_id"}).to_csv(
        out_dir / "sample_ids.csv", index=False)

    chunk_texts = list(chunks_df["text"])
    gold_ids = list(ev["gold_chunk_ids"])

    log("BM25 rankings (1024-char chunks)...")
    bm25_ord = bm25_orders(ev["question"], chunk_texts)
    bm25_rank = gold_ranks(bm25_ord, gold_ids)
    log(f"BM25 retrieval: {retrieval_summary(bm25_rank)}")

    device = "cpu"
    retriever_revision = None
    minilm_ord = hybrid_ord = None
    minilm_rank = hybrid_rank = [-1] * len(ev)
    if args.skip_minilm:
        log("MiniLM skipped (--skip-minilm): minilm/hybrid columns will be -1")
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not args.retrieval_only:
            log("WARNING: no CUDA GPU found. Inference would run on CPU and be "
                "very slow; in Colab set Runtime > Change runtime type > T4 GPU.")
        retriever_revision = resolve_revision(RETRIEVER_NAME)
        log(f"MiniLM rankings on {device}, revision {retriever_revision[:12]}...")
        minilm_ord = minilm_orders(ev["question"], chunk_texts,
                                   retriever_revision, device)
        minilm_rank = gold_ranks(minilm_ord, gold_ids)
        log(f"MiniLM retrieval: {retrieval_summary(minilm_rank)}")
        hybrid_ord = [rrf_order(minilm_ord[i], bm25_ord[i], k=RRF_K)
                      for i in range(len(ev))]
        hybrid_rank = gold_ranks(hybrid_ord, gold_ids)
        log(f"Hybrid RRF(k={RRF_K}) retrieval: {retrieval_summary(hybrid_rank)}")

    retrieval = {"minilm_rank": minilm_rank, "bm25_rank": bm25_rank,
                 "hybrid_rank": hybrid_rank}
    retrieval_metrics = {
        "bm25_1024": retrieval_summary(bm25_rank),
        "minilm_1024": retrieval_summary(minilm_rank) if minilm_ord else None,
        "hybrid_rrf_k60_1024": retrieval_summary(hybrid_rank) if hybrid_ord else None,
    }
    pd.DataFrame({
        "question_id": ev["id"], "doc_id": ev["doc_id"],
        "gold_chunk_ids": [json.dumps(sorted(g)) for g in gold_ids],
        "minilm_gold_rank": minilm_rank,
        "minilm_top5_chunk_ids": [json.dumps([int(c) for c in o[:5]])
                                  if minilm_ord else "" for o in (minilm_ord or [[]] * len(ev))],
        "bm25_gold_rank": bm25_rank,
        "bm25_top1_chunk_id": [int(o[0]) for o in bm25_ord],
        "hybrid_gold_rank": hybrid_rank,
        "hybrid_top1_chunk_id": [int(o[0]) if hybrid_ord else -1
                                 for o in (hybrid_ord or [[]] * len(ev))],
    }).to_csv(out_dir / "retrieval_per_question.csv", index=False)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "GPU (Colab T4) for inference; timings labelled _gpu, "
                    "not CPU latency/memory",
        "device": device,
        "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__,
        "config": {"seed": SEED, "eval_size": EVAL_SIZE, "chunk_size": CHUNK_SIZE,
                   "chunk_overlap": CHUNK_OVERLAP, "rrf_k": RRF_K,
                   "passage_separator": "[Passage i] headers, blank-line separated",
                   "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy, num_beams=1",
                   "generator": GENERATOR_NAME, "generator_dtype": "float32",
                   "retriever": RETRIEVER_NAME,
                   "extractive_reader": READER_NAME,
                   "reader_note": "Fine-tuned on SQuAD v2 train (supervised reader); "
                                  "best non-empty span <=30 tokens always returned",
                   "conditions": conditions, "limit": args.limit,
                   "baseline_csv_arg": args.baseline_csv},
        "sample_check": EXPECTED,
        "retrieval": retrieval_metrics,
        "revisions": {"retriever": retriever_revision, "generator": None,
                      "extractive_reader": None},
    }
    try:
        import torch
        metadata["torch"] = torch.__version__
        metadata["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            metadata["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        metadata["torch"] = None

    if args.retrieval_only:
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2),
                                                   encoding="utf-8")
        log("Retrieval-only mode: done. No inference run.")
        return 0

    # Context per condition, precomputed deterministically
    chunk_by_id = chunks_df.set_index("chunk_id")
    doc_text = dict(zip(documents["doc_id"], documents["context"]))

    def chunk_ctx(chunk_ids):
        ids = [int(c) for c in chunk_ids]
        return {"n_passages": len(ids),
                "doc_ids": [int(chunk_by_id.loc[c, "doc_id"]) for c in ids],
                "chunk_ids": ids,
                "text": (str(chunk_by_id.loc[ids[0], "text"]) if len(ids) == 1
                         else concat_passages(
                             [str(chunk_by_id.loc[c, "text"]) for c in ids]))}

    contexts = {
        "minilm_top3": [chunk_ctx(minilm_ord[i][:3]) for i in range(len(ev))],
        "minilm_top5": [chunk_ctx(minilm_ord[i][:5]) for i in range(len(ev))],
        "hybrid_rrf_top1": [chunk_ctx(hybrid_ord[i][:1]) for i in range(len(ev))],
        "extractive_reader": [chunk_ctx(minilm_ord[i][:1]) for i in range(len(ev))],
        "extractive_gold": [{"n_passages": 1, "doc_ids": [int(q.doc_id)],
                             "chunk_ids": [], "text": str(doc_text[q.doc_id])}
                            for q in ev.itertuples()],
    }

    # Generative conditions first, then free the generator before the reader
    gen_conditions = [c for c in conditions if c in GENERATIVE]
    if gen_conditions:
        generator_revision = resolve_revision(GENERATOR_NAME)
        metadata["revisions"]["generator"] = generator_revision
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2),
                                                   encoding="utf-8")
        generator = Generator(generator_revision, device)
        for cond in gen_conditions:
            run_condition(cond, ev, contexts[cond], retrieval, generator,
                          GENERATOR_NAME, generator_revision, out_dir,
                          limit=args.limit)
            build_summary(out_dir, conditions, args.baseline_csv, retrieval_metrics)
        generator.free()
        del generator

    ext_conditions = [c for c in conditions if c not in GENERATIVE]
    if ext_conditions:
        reader_revision = resolve_revision(READER_NAME)
        metadata["revisions"]["extractive_reader"] = reader_revision
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2),
                                                   encoding="utf-8")
        reader = ExtractiveReader(reader_revision, device)
        for cond in ext_conditions:
            run_condition(cond, ev, contexts[cond], retrieval, reader,
                          READER_NAME, reader_revision, out_dir,
                          limit=args.limit)
            build_summary(out_dir, conditions, args.baseline_csv, retrieval_metrics)

    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2),
                                               encoding="utf-8")
    log("ALL CONDITIONS DONE (GPU run). Outputs in: " + str(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
