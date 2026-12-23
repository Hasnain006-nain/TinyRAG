#!/usr/bin/env python3
"""
TinyRAG diagnostic experiments (Colab T4 GPU run).

IMPORTANT HARDWARE LABELLING
----------------------------
This script is designed to run generation on a Colab T4 **GPU**. Every timing
it records is GPU timing (column suffix ``_gpu``) and must never be reported
as CPU latency or CPU memory. It produces *answer-quality* evidence only:
which component (retrieval vs generation) limits Exact Match, whether BM25
end-to-end beats dense retrieval, the gold-passage (oracle) ceiling, and the
random-passage floor. CPU latency / peak-memory claims still require a CPU run.

Conditions (identical prompt + greedy decoding, SmolLM2-1.7B-Instruct, FP32
to match the original CPU run's dtype):
  1. minilm_top1    replication of TinyRAG (all-MiniLM-L6-v2, top-1 chunk)
  2. bm25_top1      BM25 (Okapi k1=1.5, b=0.75) top-1 chunk, 1024-char chunks
  3. gold_passage   oracle: the whole gold context
  4. random_passage seeded random non-gold context (noise floor)
  5. no_rag         replication of the no-retrieval baseline

Data: exact seed-42 sample of 500 SQuAD dev-v1.1 validation questions /
447 unique contexts / 529 chunks at 1024 chars, 128 overlap (verified in the
23 Dec 2026 repo audit). The script asserts these counts and stops if the
sample does not reproduce.

Outputs (per-condition CSVs are appended question-by-question, so a Colab
disconnect loses at most the in-flight question; re-running resumes):
  per_question_<condition>.csv   one row per question per condition
  per_question_all_conditions.csv  combined, written at the end
  retrieval_per_question.csv     MiniLM + BM25 gold ranks / hit flags
  sample_ids.csv                 the 500 sampled question ids, in sample order
  summary.csv / summary.json     EM/F1 per condition, Wilson CIs, hit/miss
                                 split for minilm_top1, exact McNemar vs
                                 minilm_top1, paired bootstrap F1 differences
  run_metadata.json              device, package versions, pinned HF revision
                                 hashes actually resolved, full config

Usage (Colab):  python tinyrag_diagnostic_experiments.py --output-dir <dir>
Local checks:   python tinyrag_diagnostic_experiments.py --self-test
                python tinyrag_diagnostic_experiments.py --retrieval-only \
                    --skip-minilm --squad-json dev-v1.1.json --output-dir /tmp/out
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
# Config (matches repo scripts 04/06/18/19 exactly where it matters)
# --------------------------------------------------------------------------
SEED = 42
EVAL_SIZE = 500
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128
TOP_K = 1                      # passages passed to the generator (repo: TOP_K=1)
MAX_NEW_TOKENS = 32
GENERATOR_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
RETRIEVER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
CONDITIONS = ["minilm_top1", "bm25_top1", "gold_passage", "random_passage", "no_rag"]
EXPECTED = {"questions": 500, "contexts": 447, "chunks_1024": 529}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Data: SQuAD dev-v1.1, flattened in article/paragraph/question order
# (same order as HF rajpurkar/squad validation; audit reproduced the sample)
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
                    "answer": qa["answers"][0]["text"],            # first gold (repo)
                    "answer_start": qa["answers"][0]["answer_start"],
                    "all_answers": [a["text"] for a in qa["answers"]],
                })
    return pd.DataFrame(rows)


def build_sample(df: pd.DataFrame):
    """Replicate repo scripts 04 + 06 exactly."""
    ev = df.sample(n=EVAL_SIZE, random_state=SEED).reset_index(drop=True)
    # script 06: unique documents, drop_duplicates on context (keep first title)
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

    # Gold chunks = chunks of the gold doc fully containing the answer span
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
# Retrieval: BM25 (audit formula) and MiniLM dense, gold rank per question
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def bm25_ranks_and_top1(questions, chunk_texts, gold_chunk_ids):
    """Okapi BM25, k1=1.5, b=0.75, lowercase alphanumeric tokens (audit)."""
    ctoks = [_TOKEN_RE.findall(t.lower()) for t in chunk_texts]
    n = len(ctoks)
    avgdl = float(np.mean([len(t) for t in ctoks]))
    dfreq = Counter()
    for t in ctoks:
        dfreq.update(set(t))
    idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in dfreq.items()}
    tf_list = [Counter(t) for t in ctoks]
    doc_len = np.array([len(t) for t in ctoks], dtype=float)
    # inverted index: term -> [(chunk_id, tf), ...]
    postings = defaultdict(list)
    for j, tf in enumerate(tf_list):
        for w, f in tf.items():
            postings[w].append((j, f))

    ranks, top1, top1_score = [], [], []
    for qi, question in enumerate(questions):
        scores = np.zeros(n)
        for w in set(_TOKEN_RE.findall(question.lower())):
            if w not in idf:
                continue
            for j, f in postings[w]:
                scores[j] += idf[w] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * doc_len[j] / avgdl))
        order = np.argsort(-scores, kind="stable")
        pos = {int(cid): k + 1 for k, cid in enumerate(order)}
        ranks.append(min(pos[g] for g in gold_chunk_ids[qi]))
        top1.append(int(order[0]))
        top1_score.append(float(scores[order[0]]))
    return ranks, top1, top1_score


def resolve_revision(repo_id: str) -> str:
    """Resolve the current HF revision hash so the run is pinned + recorded."""
    from huggingface_hub import HfApi
    sha = HfApi().model_info(repo_id).sha
    if not sha:
        raise RuntimeError(f"Could not resolve revision for {repo_id}")
    return sha


def minilm_ranks_and_top1(questions, chunk_texts, gold_chunk_ids, revision, device):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(RETRIEVER_NAME, revision=revision, device=device)
    chunk_emb = model.encode(chunk_texts, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    q_emb = model.encode(list(questions), normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False)
    scores = q_emb @ chunk_emb.T          # exact cosine (normalized)
    ranks, top1, top1_score = [], [], []
    for qi in range(len(questions)):
        order = np.argsort(-scores[qi], kind="stable")
        pos = {int(cid): k + 1 for k, cid in enumerate(order)}
        ranks.append(min(pos[g] for g in gold_chunk_ids[qi]))
        top1.append(int(order[0]))
        top1_score.append(float(scores[qi][order[0]]))
    del model
    return ranks, top1, top1_score


def retrieval_summary(ranks) -> dict:
    r = np.asarray(ranks, dtype=float)
    return {"recall_at_1": float((r <= 1).mean()),
            "recall_at_5": float((r <= 5).mean()),
            "recall_at_10": float((r <= 10).mean()),
            "mrr": float((1.0 / r).mean()),
            "mean_first_gold_rank": float(r.mean())}


# --------------------------------------------------------------------------
# Metrics (SQuAD normalization, identical to repo script 19)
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
    """Primary scores use the first gold answer (repo convention); *_max use
    the best over all SQuAD reference answers, reported alongside."""
    return {
        "exact_match": exact_match(prediction, first_gold),
        "token_f1": token_f1(prediction, first_gold),
        "exact_match_max": max(exact_match(prediction, g) for g in all_golds),
        "token_f1_max": max(token_f1(prediction, g) for g in all_golds),
    }


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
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
# Prompts (verbatim from repo scripts 18 and 19)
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
# Generation (GPU; FP32 to match original dtype; greedy, 32 tokens, batch 1)
# --------------------------------------------------------------------------
class Generator:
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

    def generate(self, prompt: str):
        torch = self.torch
        tok = self.tokenizer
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
        answer = tok.decode(out_tokens, skip_special_tokens=True).strip()
        return answer, seconds, int(input_len), int(len(out_tokens))


# --------------------------------------------------------------------------
# Per-condition checkpointed run
# --------------------------------------------------------------------------
ROW_FIELDS = [
    "question_id", "condition", "question", "gold_answer_first", "gold_answers_all",
    "prediction", "exact_match", "token_f1", "exact_match_max", "token_f1_max",
    "context_doc_id", "context_chunk_id", "context_text",
    "minilm_gold_rank", "minilm_hit_top1", "minilm_hit_top5",
    "bm25_gold_rank", "bm25_hit_top1", "bm25_hit_top5",
    "generation_seconds_gpu", "input_tokens", "output_tokens",
    "device", "generator_revision",
]


def run_condition(condition, ev, contexts, retrieval, generator, out_dir, limit=None):
    """contexts: list (per question) of (doc_id, chunk_id_or_blank, text_or_None).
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
            doc_id, chunk_id, ctx_text = contexts[i]
            prompt = (build_baseline_prompt(q.question) if condition == "no_rag"
                      else build_rag_prompt(q.question, ctx_text))
            try:
                answer, seconds, in_tok, out_tok = generator.generate(prompt)
            except Exception as exc:  # record, do not lose the whole run
                answer, seconds, in_tok, out_tok = f"[GENERATION_ERROR: {exc}]", float("nan"), -1, -1
            scores = score_prediction(answer, q.answer, q.all_answers)
            writer.writerow({
                "question_id": q.id, "condition": condition, "question": q.question,
                "gold_answer_first": q.answer,
                "gold_answers_all": json.dumps(q.all_answers),
                "prediction": answer, **scores,
                "context_doc_id": doc_id, "context_chunk_id": chunk_id,
                "context_text": ctx_text if ctx_text is not None else "",
                "minilm_gold_rank": retrieval["minilm_rank"][i],
                "minilm_hit_top1": int(0 < retrieval["minilm_rank"][i] <= 1),
                "minilm_hit_top5": int(0 < retrieval["minilm_rank"][i] <= 5),
                "bm25_gold_rank": retrieval["bm25_rank"][i],
                "bm25_hit_top1": int(retrieval["bm25_rank"][i] <= 1),
                "bm25_hit_top5": int(retrieval["bm25_rank"][i] <= 5),
                "generation_seconds_gpu": seconds,
                "input_tokens": in_tok, "output_tokens": out_tok,
                "device": generator.device,
                "generator_revision": generator.revision,
            })
            fh.flush()
            if done_i % 25 == 0 or done_i == len(todo):
                rate = done_i / max(time.perf_counter() - t0, 1e-9)
                eta_min = (len(todo) - done_i) / rate / 60 if rate else float("nan")
                log(f"{condition}: {done_i}/{len(todo)} "
                    f"({rate:.2f} q/s GPU, ETA {eta_min:.1f} min)")
    return path


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def build_summary(out_dir, conditions):
    frames = {}
    for cond in conditions:
        p = out_dir / f"per_question_{cond}.csv"
        if p.exists() and p.stat().st_size > 0:
            frames[cond] = pd.read_csv(p, dtype={"question_id": str})
    if not frames:
        log("No per-condition files found; summary skipped")
        return None

    summary = {"hardware_note": "Generation ran on GPU (Colab T4). "
                                "generation_seconds_gpu is GPU time, never CPU latency.",
               "conditions": {}}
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
            "mean_generation_seconds_gpu": float(df["generation_seconds_gpu"].mean()),
            "median_generation_seconds_gpu": float(df["generation_seconds_gpu"].median()),
        }
        summary["conditions"][cond] = entry
        rows.append({"condition": cond, **entry,
                     "exact_match_wilson95_pct": json.dumps(entry["exact_match_wilson95_pct"])})

    # Retrieval hit/miss EM/F1 split for the replication condition
    if "minilm_top1" in frames:
        df = frames["minilm_top1"]
        split = {}
        for label, mask in [("hit_top1", df["minilm_hit_top1"] == 1),
                            ("miss_top1", df["minilm_hit_top1"] == 0),
                            ("hit_top5", df["minilm_hit_top5"] == 1),
                            ("miss_top5", df["minilm_hit_top5"] == 0)]:
            sub = df[mask]
            split[label] = {
                "n_questions": int(len(sub)),
                "exact_match_pct": 100 * sub["exact_match"].mean() if len(sub) else None,
                "exact_match_wilson95_pct": (
                    [100 * x for x in wilson_ci(int(sub["exact_match"].sum()), len(sub))]
                    if len(sub) else None),
                "token_f1": float(sub["token_f1"].mean()) if len(sub) else None,
            }
        summary["minilm_top1_hit_miss_split"] = split

        # Paired tests vs minilm_top1 (aligned on question_id)
        ref = df.set_index("question_id").sort_index()
        paired = {}
        for cond, other in frames.items():
            if cond == "minilm_top1":
                continue
            o = other.set_index("question_id").sort_index()
            common = ref.index.intersection(o.index)
            paired[cond] = {
                "n_paired": int(len(common)),
                "mcnemar_em_vs_minilm_top1": mcnemar_exact(
                    ref.loc[common, "exact_match"], o.loc[common, "exact_match"]),
                "f1_diff_vs_minilm_top1": paired_bootstrap_f1_diff(
                    ref.loc[common, "token_f1"], o.loc[common, "token_f1"]),
            }
        summary["paired_vs_minilm_top1"] = paired

    combined = pd.concat(frames.values(), ignore_index=True)
    combined.to_csv(out_dir / "per_question_all_conditions.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("Summary written: summary.csv / summary.json / per_question_all_conditions.csv")
    for cond, e in summary["conditions"].items():
        log(f"  {cond}: EM {e['exact_match_pct']:.1f}%  F1 {e['token_f1']:.4f}  "
            f"(n={e['n_questions']}, GPU)")
    return summary


# --------------------------------------------------------------------------
# Self-test (no downloads, no models): metrics + statistics sanity
# --------------------------------------------------------------------------
def self_test() -> None:
    assert exact_match("The Nile", "Nile") == 1
    assert exact_match("Nile River", "Nile") == 0
    assert token_f1("Nile", "Nile") == 1.0
    assert token_f1("Amazon", "Nile") == 0.0
    assert abs(token_f1("Nile River", "Nile") - 2 / 3) < 1e-9
    lo, hi = wilson_ci(186, 500)
    assert abs(lo - 0.331) < 0.002 and abs(hi - 0.415) < 0.002, (lo, hi)
    mc = mcnemar_exact([1] * 163 + [0] * 4 + [1] * 23 + [0] * 310,
                       [0] * 163 + [1] * 4 + [1] * 23 + [0] * 310)
    assert mc["reference_only_correct"] == 163 and mc["other_only_correct"] == 4
    assert abs(mc["exact_two_sided_p"] - 3.4e-43) / 3.4e-43 < 0.05, mc
    assert "shortest answer phrase" in build_rag_prompt("Q?", "CTX")
    assert "Context:" not in build_baseline_prompt("Q?")
    print("SELF-TEST PASSED: metrics, Wilson CI, exact McNemar, prompts")


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", default=os.environ.get("TINYRAG_OUTPUT_DIR", "/content/tinyrag_diagnostic_outputs"),
                    help="Where CSVs/JSON are written (Drive folder if mounted)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS),
                    help="Comma-separated subset of: " + ",".join(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None,
                    help="Smoke test: only first N questions per condition")
    ap.add_argument("--squad-json", default=None, help="Local dev-v1.1.json path")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="Sample + retrieval ranks only; no generation")
    ap.add_argument("--skip-minilm", action="store_true",
                    help="BM25 only (for local CPU validation without downloads)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        ap.error(f"Unknown conditions: {unknown}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output dir: {out_dir}")
    log("HARDWARE: generation on GPU (Colab T4). Timings are GPU seconds, "
        "never CPU latency/memory.")

    df = load_squad(Path(args.squad_json) if args.squad_json else None, out_dir)
    log(f"SQuAD dev rows: {len(df)}, unique contexts: {df['context'].nunique()}")
    ev, documents, chunks_df = build_sample(df)
    ev[["id", "title", "doc_id"]].rename(columns={"id": "question_id"}).to_csv(
        out_dir / "sample_ids.csv", index=False)

    chunk_texts = list(chunks_df["text"])
    gold_ids = list(ev["gold_chunk_ids"])

    log("BM25 retrieval (1024-char chunks)...")
    bm25_rank, bm25_top1, _ = bm25_ranks_and_top1(ev["question"], chunk_texts, gold_ids)
    log(f"BM25 retrieval: {retrieval_summary(bm25_rank)}")

    device = "cpu"
    retriever_revision = None
    if args.skip_minilm:
        minilm_rank, minilm_top1 = [-1] * len(ev), [-1] * len(ev)
        log("MiniLM skipped (--skip-minilm): minilm columns will be -1")
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not args.retrieval_only:
            log("WARNING: no CUDA GPU found. Generation would run on CPU and be "
                "very slow; in Colab set Runtime > Change runtime type > T4 GPU.")
        retriever_revision = resolve_revision(RETRIEVER_NAME)
        log(f"MiniLM retrieval on {device}, revision {retriever_revision[:12]}...")
        minilm_rank, minilm_top1, _ = minilm_ranks_and_top1(
            ev["question"], chunk_texts, gold_ids, retriever_revision, device)
        log(f"MiniLM retrieval: {retrieval_summary(minilm_rank)}")

    retrieval = {"minilm_rank": minilm_rank, "bm25_rank": bm25_rank}
    pd.DataFrame({
        "question_id": ev["id"], "doc_id": ev["doc_id"],
        "gold_chunk_ids": [json.dumps(sorted(g)) for g in gold_ids],
        "minilm_gold_rank": minilm_rank,
        "minilm_hit_top1": [int(0 < r <= 1) for r in minilm_rank],
        "minilm_hit_top5": [int(0 < r <= 5) for r in minilm_rank],
        "minilm_top1_chunk_id": minilm_top1,
        "bm25_gold_rank": bm25_rank,
        "bm25_hit_top1": [int(r <= 1) for r in bm25_rank],
        "bm25_hit_top5": [int(r <= 5) for r in bm25_rank],
        "bm25_top1_chunk_id": bm25_top1,
    }).to_csv(out_dir / "retrieval_per_question.csv", index=False)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "GPU (Colab T4) for generation; timings labelled _gpu, "
                    "not CPU latency/memory",
        "device": device,
        "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__,
        "config": {"seed": SEED, "eval_size": EVAL_SIZE, "chunk_size": CHUNK_SIZE,
                   "chunk_overlap": CHUNK_OVERLAP, "top_k_to_generator": TOP_K,
                   "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy, num_beams=1",
                   "generator": GENERATOR_NAME, "generator_dtype": "float32",
                   "retriever": RETRIEVER_NAME, "conditions": conditions,
                   "limit": args.limit},
        "sample_check": EXPECTED,
        "retrieval": {"bm25_1024": retrieval_summary(bm25_rank),
                      "minilm_1024": (retrieval_summary(minilm_rank)
                                      if not args.skip_minilm else None)},
        "revisions": {"retriever": retriever_revision, "generator": None},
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
        log("Retrieval-only mode: done. No generation run.")
        return 0

    # Context per condition, precomputed deterministically
    chunk_by_id = chunks_df.set_index("chunk_id")
    doc_text = dict(zip(documents["doc_id"], documents["context"]))
    rng = np.random.default_rng(SEED)
    all_doc_ids = np.array(sorted(doc_text))
    random_doc = []
    for q in ev.itertuples():           # seeded, in sample order, non-gold doc
        choices = all_doc_ids[all_doc_ids != q.doc_id]
        random_doc.append(int(choices[rng.integers(len(choices))]))

    contexts = {
        "minilm_top1": [(int(chunk_by_id.loc[c, "doc_id"]), int(c),
                         str(chunk_by_id.loc[c, "text"])) for c in minilm_top1],
        "bm25_top1": [(int(chunk_by_id.loc[c, "doc_id"]), int(c),
                       str(chunk_by_id.loc[c, "text"])) for c in bm25_top1],
        "gold_passage": [(int(q.doc_id), "", str(doc_text[q.doc_id]))
                         for q in ev.itertuples()],
        "random_passage": [(d, "", str(doc_text[d])) for d in random_doc],
        "no_rag": [("", "", None)] * len(ev),
    }

    generator_revision = resolve_revision(GENERATOR_NAME)
    metadata["revisions"]["generator"] = generator_revision
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2),
                                               encoding="utf-8")
    generator = Generator(generator_revision, device)

    for cond in conditions:
        run_condition(cond, ev, contexts[cond], retrieval, generator, out_dir,
                      limit=args.limit)
        build_summary(out_dir, conditions)   # refresh after each condition

    log("ALL CONDITIONS DONE (GPU run). Outputs in: " + str(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
