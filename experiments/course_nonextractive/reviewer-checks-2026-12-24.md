# Reviewer-objection quick wins, 24 Dec 2026 (no new generation)

All on 75 answerable non-extractive questions, existing predictions/judgements.
Bootstrap: paired per-question, 20,000 resamples, seed 42.

## Paired stats (AI-judged coverage)
- gen - single-span ext: +0.403, 95% CI 0.353-0.452, 71W/4T/0L, sign p=8.5e-22, Wilcoxon p=2.0e-13
- gen - noRAG: +0.146, CI 0.093-0.201, 41/23/11, sign p=3.6e-05, Wilcoxon p=2.1e-06
- per type gen-ext: synthesis +0.350 CI 0.265-0.435; conceptual +0.428 CI 0.365-0.493; comparison +0.430 CI 0.333-0.533

## Answer length
- words mean/median: ext 7.4/6, gen 71.0/74, noRAG 73.6/71 (retrieval contrast length-matched naturally)
- within gen: Pearson r=0.14, Spearman 0.08; slope +0.013 coverage per 10 words
- shortest gen quartile 17-52w coverage 0.472 vs ext 0.137 same questions; gen <=50w n=17: 0.493 vs 0.145
- coverage/100 words aggregate: ext 2.33, gen 0.81, noRAG 0.58 (span states at most part of one KP)

## Lexical judge-free check (stemmed content-word overlap per key point)
- ext 0.114, gen 0.481, noRAG 0.318, multi-span 0.463 (80-word variant 0.494)
- gen vs ext lexical: +0.368, 73W/1T/1L; gen vs noRAG +0.163, 58/5/12
- lexical vs AI judge: pooled Pearson 0.79, Spearman 0.78 (n=225); per condition ext 0.78, gen 0.66, noRAG 0.47
- caveat: key points derived from slides, lexical favours verbatim slide text

## Multi-span sentence-selection baseline (same top-3 slides, no generation)
- TF-IDF cosine fragment ranking, up to 5 non-redundant fragments, per-question word budget = gen answer length; mean 60.2w median 61
- AI-judged same rubric by Muse, unblinded to fragment form: pooled 0.492 (synthesis 0.375, conceptual 0.527, comparison 0.573)
- gen - multispan: +0.083 CI 0.007-0.159, 41/11/23, Wilcoxon p=0.038; excl. 5 leaning: 0.557 vs 0.479, +0.078 CI 0.007-0.149
- per type gen-multispan ns: synthesis +0.090 CI -0.005-0.180, conceptual +0.110 CI -0.018-0.240, comparison +0.048 CI -0.112-0.212
- multispan - ext: +0.320 CI 0.258-0.382; multispan - noRAG: +0.063 CI -0.013-0.140
- multispan predictions contain verbatim slide text: kept in hidden_files only, NOT in GitHub staging/supplementary

## Human eval pack
- ~/workspace/your_files/tinyrag-paper/Human-Eval-Pack-30.txt + Human-Eval-Scoring-Sheet-30.csv
- 30 answerable, stratified 10/type, seed 42, A/B randomised (15 A=gen), key in hidden_files/human-eval-key-30.json
- Status: prepared, NOT scored. No human-validation claim until independent scoring + agreement vs AI judge.
