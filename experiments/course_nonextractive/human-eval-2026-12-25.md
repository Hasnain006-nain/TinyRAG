# Blind human evaluation — 30-question subset (25 Dec 2026)

One independent human evaluator (not named; not shown slides, results or system identities) blind-scored 30 stratified answerable non-extractive questions (10 synthesis, 10 conceptual, 10 comparison; seed 42). Generation (Q4 top-3) and single-span extraction (top-1) answers were anonymised A/B in randomised order; per-key-point scores 0/0.5/1 plus factual-error counts. Multi-span, no-retrieval and unanswerable conditions were NOT human-scored. Sheet verified complete: 60 answers, 236 key-point cells, all values in {0, 0.5, 1}, date 2026-12-25.

## Coverage (mean key-point coverage)

| Condition | Human overall | AI judge same 30 | Human synthesis | Human conceptual | Human comparison |
|---|---:|---:|---:|---:|---:|
| Generation Q4 top-3 | 0.525 | 0.529 | 0.475 | 0.613 | 0.488 |
| Single-span extraction | 0.110 | 0.131 | 0.075 | 0.154 | 0.100 |

- Human paired difference: +0.415 (paired bootstrap 95% CI 0.328–0.504, 20,000 resamples, seed 42); 27 wins / 3 ties / 0 losses; sign p = 1.5e-8; Wilcoxon p = 5.1e-6.
- AI judge same subset: +0.399 (95% CI 0.324–0.474); 28/2/0. Full 75 AI-judged: 0.574 vs 0.172, +0.403.
- Per-type human differences: synthesis +0.400 (CI 0.225–0.575, 9/1/0), conceptual +0.458 (CI 0.371–0.567, 10/0/0), comparison +0.388 (CI 0.213–0.563, 8/2/0).

## Human vs AI judge agreement

- Per-answer coverage (n=60): Pearson r = 0.96, Spearman rho = 0.96; generation only r = 0.93, extraction only r = 0.87.
- Mean absolute difference 0.046; mean signed (human − AI) −0.013 (generation −0.004, extraction −0.021).
- Per key point (n=236): exact agreement 88.1%, all disagreements one half-point step; Cohen kappa 0.80, linear-weighted 0.85, quadratic-weighted 0.91.

## Factual errors (human-flagged)

- Generation: 19 errors in 8/30 answers (0.63 per answer); synthesis 5 in 3 answers, conceptual 1 in 1, comparison 13 in 4.
- Extraction: 0 in 30 answers (spans copy slide text; errors of omission, not commission).

## Interpretation

Human scoring confirms the AI judge's ordering and approximate gap against the single-span reader; it does not human-validate the +0.083 residual over the multi-span baseline (not scored), and one evaluator gives no inter-rater reliability. Per-answer scores: human_eval_30_scores.csv (no evaluator name, no slide text, no factual-error notes).
