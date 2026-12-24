"""Merge predictions.jsonl + judgements.json (Muse AI judge, not human) -> CSV/JSON + summary.
judgements.json: {qid: {system: {key_point_scores:[0/0.5/1...] or refusal_class, note}}}
Answerable score = mean of per-key-point 0/0.5/1 coverage.
Unanswerable: refusal_class in {correct_refusal, partial_hedge, hallucinated_answer};
score 1 / 0.5 / 0 respectively. Extractive on unanswerable: span always returned,
classed unsupported_answer unless span itself states absence (it cannot refuse by design).
"""
import json, csv, os, statistics
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
qa = {q["qid"]: q for q in json.load(open(f"{HERE}/qa_nonextractive_100.json"))}
preds = [json.loads(l) for l in open(f"{HERE}/predictions.jsonl") if l.strip()]
jud = json.load(open(f"{HERE}/judgements.json"))
SYSTEMS = ["extractive_top1", "q4_top3", "q4_norag"]
REF = {"correct_refusal": 1.0, "partial_hedge": 0.5, "unsupported_answer": 0.0}
rows = []
for p in sorted(preds, key=lambda r: r["qid"]):
    q = qa[p["qid"]]; j = jud[str(p["qid"])]
    row = dict(qid=p["qid"], course=p["course"], type=p["type"], question=p["question"],
               source_slides=";".join(map(str, q["source_slides"])),
               retrieved_top3_slides=";".join(map(str, p["retrieved_top3_slides"])),
               retrieved_top5_slides=";".join(map(str, p["retrieved_top5_slides"])),
               any_source_in_top1=int(bool(set(q["source_slides"]) & {p["top1_slide"]})) if q["source_slides"] else "",
               any_source_in_top3=int(bool(set(q["source_slides"]) & set(p["retrieved_top3_slides"]))) if q["source_slides"] else "",
               source_coverage_top3=round(len(set(q["source_slides"]) & set(p["retrieved_top3_slides"]))/len(q["source_slides"]),4) if q["source_slides"] else "",
               reference_answer=q["reference_answer"],
               key_points=" | ".join(q["key_points"]),
               authored_by=q["authored_by"], judge="Muse (AI), not human")
    for s in SYSTEMS + (["q4_top3_refusal"] if p["type"] == "unanswerable" else []):
        key = "extractive" if s == "extractive_top1" else s
        row[s + "_pred"] = p[key + "_pred"]
        row[s + "_ms"] = p.get(key + "_ms", "")
        jj = j[s]
        if p["type"] == "unanswerable":
            row[s + "_refusal_class"] = jj["refusal_class"]
            row[s + "_score"] = REF[jj["refusal_class"]]
            row[s + "_key_point_scores"] = ""
        else:
            kps = jj["key_point_scores"]
            assert len(kps) == len(q["key_points"]), (p["qid"], s, kps)
            assert all(v in (0, 0.5, 1) for v in kps)
            row[s + "_key_point_scores"] = ";".join(map(str, kps))
            row[s + "_score"] = round(sum(kps) / len(kps), 4)
            row[s + "_refusal_class"] = ""
        row[s + "_judge_note"] = jj.get("note", "")
    rows.append(row)

fields = list(rows[0].keys())
for r in rows:
    for f in r:
        if f not in fields: fields.append(f)
with open(f"{HERE}/results_per_question.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in rows: w.writerow({k: r.get(k, "") for k in fields})
json.dump(rows, open(f"{HERE}/results_per_question.json", "w"), indent=1)

def agg(sel, s):
    vals = [r[s + "_score"] for r in rows if sel(r) and r.get(s + "_score") != ""]
    return round(statistics.mean(vals), 3) if vals else None
summary = {"n": len(rows), "judge": "Muse (AI), not human; questions author-reviewed 24 Dec 2026, 15 corrected, affected predictions re-judged",
           "by_type_x_system": {}, "by_course_x_system_answerable": {},
           "unanswerable_refusal_counts": {}, "retrieval": {}, "latency_ms_median": {}}
for t in ["synthesis", "conceptual", "comparison", "unanswerable"]:
    summary["by_type_x_system"][t] = {s: agg(lambda r, t=t: r["type"] == t, s)
                                      for s in SYSTEMS + (["q4_top3_refusal"] if t == "unanswerable" else [])}
summary["by_type_x_system"]["answerable_all"] = {
    s: agg(lambda r: r["type"] != "unanswerable", s) for s in SYSTEMS}
summary["by_type_x_system"]["all_100"] = {s: agg(lambda r: True, s) for s in SYSTEMS}
for c in sorted({r["course"] for r in rows}):
    summary["by_course_x_system_answerable"][c] = {
        s: agg(lambda r, c=c: r["course"] == c and r["type"] != "unanswerable", s) for s in SYSTEMS}
for s in SYSTEMS + ["q4_top3_refusal"]:
    cnt = defaultdict(int)
    for r in rows:
        if r["type"] == "unanswerable": cnt[r[s + "_refusal_class"]] += 1
    summary["unanswerable_refusal_counts"][s] = dict(cnt)
for t in ["synthesis", "conceptual", "comparison"]:
    sel = [r for r in rows if r["type"] == t]
    summary["retrieval"][t] = dict(
        any_source_top1=round(statistics.mean(r["any_source_in_top1"] for r in sel), 3),
        any_source_top3=round(statistics.mean(r["any_source_in_top3"] for r in sel), 3),
        mean_source_coverage_top3=round(statistics.mean(r["source_coverage_top3"] for r in sel), 3))
for s, key in [("extractive_top1", "extractive"), ("q4_top3", "q4_top3"),
               ("q4_norag", "q4_norag"), ("q4_top3_refusal", "q4_top3_refusal")]:
    vals = [p[key + "_ms"] for p in preds if key + "_ms" in p]
    if vals: summary["latency_ms_median"][s] = round(statistics.median(vals))
# head-to-head answerable
hh = defaultdict(int)
for r in rows:
    if r["type"] == "unanswerable": continue
    a, b = r["q4_top3_score"], r["extractive_top1_score"]
    hh["q4_top3_win" if a > b else "extractive_win" if b > a else "tie"] += 1
    c = r["q4_norag_score"]
    hh["q4_top3_beats_norag" if a > c else "norag_beats_top3" if c > a else "top3_norag_tie"] += 1
summary["head_to_head_answerable_75"] = dict(hh)
LEANING=[64,68,72,73,75]
summary["extractive_leaning_comparison_qids"]=LEANING
summary["sensitivity_excluding_extractive_leaning"]={
 "comparison_n20":{s: agg(lambda r: r["type"]=="comparison" and r["qid"] not in LEANING, s) for s in SYSTEMS},
 "answerable_n70":{s: agg(lambda r: r["type"]!="unanswerable" and r["qid"] not in LEANING, s) for s in SYSTEMS},
 "leaning_only_n5":{s: agg(lambda r: r["qid"] in LEANING, s) for s in SYSTEMS}}
hh2=defaultdict(int)
for r in rows:
    if r["type"]=="unanswerable" or r["qid"] in LEANING: continue
    a,b=r["q4_top3_score"],r["extractive_top1_score"]
    hh2["q4_top3_win" if a>b else "extractive_win" if b>a else "tie"]+=1
summary["head_to_head_answerable_excl_leaning_n70"]=dict(hh2)
json.dump(summary, open(f"{HERE}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
