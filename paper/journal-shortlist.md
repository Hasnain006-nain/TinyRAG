# TinyRAG journal shortlist — checked 23 Dec 2026

Paper: empirical evaluation of CPU-only RAG QA on a consumer laptop (all-MiniLM-L6-v2 + SmolLM2-1.7B-Instruct, 500 SQuAD questions; BM25/gold/random/extractive baselines being added; quantization + corpus scaling planned; low-resource education motivation).
Constraints: Q1 level wanted, Q2 honest fallback, FREE submission — no APC the author must pay.
Quartiles below are SCImago SJR 2025 edition (Scopus data as of March 2026) unless stated. JCR/WoS quartiles can differ; if the institution requires JCR, re-check separately. "Free" for hybrid journals = subscription route ("no publication fee charged to authors" on official pages); optional Open Access is paid and must NOT be selected. Re-confirm fees in the submission system before submitting.

## Ranked top 3 recommendation

### 1. Information Processing & Management (Elsevier) — first target
- Scope fit: best match — information retrieval/search, QA/RAG evaluation, critical applications; education motivation fits an information-use framing.
- Quartile: Q1, SJR 1.845 (2025), Information Systems and Library and Information Sciences.
- Free status: FREE via subscription route (no publication fee). Optional OA APC USD 3,350 excl. taxes — do not select OA.
- Article type: Research / Critical Application. Length: not stated in guide sections checked.
- Honest reasoning: strongest scope fit of all candidates, so lowest desk-reject risk on fit; still a Q1 stretch — needs the full baseline set (BM25, gold, random, extractive), error analysis, quantization and corpus scaling to be credible. Current evidence alone (500 SQuAD, one retriever/generator) is not enough.

### 2. Neural Computing and Applications (Springer London) — strong second
- Scope fit: practical neural computing, benchmarks, performance measures, system engineering — matches CPU-only evaluation + quantization/scaling.
- Quartile: Q1, SJR 1.067 (2025), Software and Artificial Intelligence.
- Free status: FREE via subscription route ("no APC charges apply"). Optional OA APC USD 3,190 / EUR 2,590 / GBP 2,290.
- Article type: Original Article. Length: no limit stated on pages checked.
- Honest reasoning: benchmark/performance scope is more forgiving of an empirical evaluation than novelty-driven AI journals; realistic Q1 attempt once experiments are complete, Q2-level evidence may still pass here.

### 3. Education and Information Technologies (Springer Nature) — education-framed option
- Scope fit: IT + education intersection, all levels; needs a conceptual framework and a clear education theory/practice link. Review papers no longer accepted.
- Quartile: Q1, SJR 2.131 (2025), Education / E-learning / Library & Information Sciences.
- Free status: FREE via subscription (hybrid) route; optional OA APC recorded USD 3,690 (exact amount not directly verified on official page in this check — confirm at submission, do not select OA).
- Article type: original research article; no hard word limit verified (abstract 150–250).
- Honest reasoning: best fit IF the paper gains an education-facing evaluation (course-material QA, privacy/offline use, cost per student). With SQuAD-only evidence it is weak here; with course-material results it becomes a genuine Q1 candidate.

### Honest Q2 fallback
- **Language Resources and Evaluation** (Springer Nature): Q1 in Linguistics & Language / Library & Information Sciences, **Q2 in Computer Science Applications and Education** (SJR 0.574, 2025). FREE subscription route (optional OA USD 3,590). Full-length typically 18–25 pages. Evaluation/benchmarking framing fits; risk: SQuAD reuse is not a new resource, so frame as evaluation methodology. This is the realistic fallback if Q1 attempts fail.
- Note: no other free candidate checked was Q2 in its main CS category — most free-route journals here are Q1 on Scimago, which makes acceptance, not quartile, the binding constraint.

## Full shortlist (12)

| Journal (publisher) | Scope fit | Quartile (SCImago 2025) | Fee (official page) | Type / length | AI disclosure |
|---|---|---|---|---|---|
| Information Processing & Management (Elsevier) | Best: IR/QA/RAG evaluation, critical applications | Q1 IS & LIS, SJR 1.845 | **Free subscription**; OA USD 3,350 | Research/Critical Application; length not stated | Elsevier declaration before references |
| Neural Computing and Applications (Springer) | Strong: benchmarks, performance, systems | Q1 Software & AI, SJR 1.067 | **Free subscription**; OA USD 3,190 | Original Article; no limit stated | Springer Nature declaration |
| Education and Information Technologies (Springer) | Strong if education evaluation added | Q1 Education/E-learning, SJR 2.131 | **Free subscription**; OA ~USD 3,690 (unverified exact) | Research article; abstract 150–250 | Springer Nature declaration |
| Expert Systems with Applications (Elsevier) | Good: intelligent systems, IR, education listed; needs genuine system contribution | Q1 AI & CS Applications, SJR 1.939 | **Free subscription**; OA USD 3,630 (recheck, indexed copies varied) | Original papers; length not stated | Elsevier declaration before references |
| International Journal of Educational Technology in Higher Education (Springer/UOC) | Free Q1 but very selective; needs higher-ed learning framing + implications | Q1 E-learning, SJR 7.947 | **FREE, APC covered by Universitat Oberta de Catalunya** | Research Article 4,500–8,000 words | LLM use documented in Methods |
| Language Resources and Evaluation (Springer) | Moderate: evaluation/benchmarking; resource framing needed | Q1 Ling/LIS; **Q2 CS Applications, Education**, SJR 0.574 | **Free subscription**; OA USD 3,590 | Full-length 18–25 pp | Springer Nature declaration |
| Knowledge-Based Systems (Elsevier) | Moderate: AI/KBS, education application listed; novelty bar high | Q1 AI/IS/Software, SJR 1.753 | **Free subscription**; OA USD 3,240 (recheck) | Original research; length unverified | Elsevier general policy |
| Journal of Systems and Software (Elsevier) | Weak–moderate: SE for AI systems, empirical validation | Q1 Software/IS/Hardware, SJR 0.950 | **Free subscription**; OA USD 3,670 | Regular/In Practice; length not stated | Elsevier declaration |
| Computers and Education: Artificial Intelligence (Elsevier) | Strongest topical fit, but education contribution required | Q1 AI/CS Apps/Education, SJR 7.083 | ⚠️ APC USD 3,620, no free route found — EXCLUDE under free constraint | Research Paper; abstract ≤250 | Elsevier declaration |
| IEEE Access (IEEE) | Good technical fit, multidisciplinary | Q1 SCImago CS misc. SJR 0.884 (JCR Q2 per secondary sources) | ⚠️ APC USD 2,160 (2026) — EXCLUDE unless waiver/funding confirmed | <20 pp recommended | IEEE: disclose AI in Acknowledgements |
| PeerJ Computer Science (PeerJ) | Clean CS fit, judged on soundness | **Q2** CS misc., SJR 0.618 | ⚠️ APC USD 2,370 — EXCLUDE under free constraint | Research/AI Application Article | Undisclosed GenAI = misconduct |
| Natural Language Processing (Cambridge UP) | Strong NLP fit, low-resource encouraged | Q1 Linguistics; Q2 AI/Software | ⚠️ Wholly Gold OA, APC USD 3,655; waiver only after acceptance — NOT free by default | Article/Squib/Survey; length not stated | Cambridge: declare in acknowledgements/Methods |

Also checked and not shortlisted: Applied Soft Computing (Q1, free subscription, OA USD 3,270 — weak fit, no soft-computing novelty, desk-reject risk); Engineering Applications of AI (Q1, free subscription, OA USD 3,040, max 50 pp — education QA is not clearly engineering); Future Generation Computer Systems (Q1, free subscription, OA USD 3,270, max 18 pp — HPC/cloud centre, single-laptop study is a mismatch); Information Sciences (Q1, free subscription, OA USD 3,040 — novelty bar high); ACM Transactions on Intelligent Systems and Technology (Q1 SJR 2.065, strong fit BUT 100% OA from 2026, APC USD 1,800 list — not free unless ACM Open institution/waiver confirmed); Heliyon (Q1 Multidisciplinary, APC USD 2,270 — excluded); PLOS ONE (Q1 SCImago Multidisciplinary / JCR Q2 secondary, fee USD 2,477 — excluded).

## AI-use disclosure (all shortlisted publishers)
Elsevier and Springer Nature both require a generative-AI declaration (Elsevier: separate section before references; Springer: declaration + Methods for research use), AI cannot be an author, basic grammar/spelling exempt. The paper must therefore carry an honest AI-use statement; tools must not be used to disguise AI-written text as human.

## Caveats
- APC figures from official/indexed official pages at check date; some varied by crawl date — verify live figure and the free subscription option in the submission system before submitting.
- Waiver eligibility (Research4Life, IEEE low-income, PLOS assistance, Cambridge COEI, ACM geographic) was NOT verified for this author/affiliation; do not treat APC journals as free.
- Whether AIU has Cambridge/ACM Open agreements covering APCs is unverified.
- Quartile ≠ acceptance: with current evidence the paper is Q2-realistic after the planned experiments; Q1 needs the full baseline set + error analysis + quantization + scaling, and ideally course-material evaluation for education journals.

## Official URLs
- IP&M: https://www.sciencedirect.com/journal/information-processing-and-management ; guide: https://www.sciencedirect.com/journal/information-processing-and-management/publish/guide-for-authors
- Neural Computing and Applications: https://link.springer.com/journal/521/how-to-publish-with-us
- Education and Information Technologies: https://link.springer.com/journal/10639/aims-and-scope
- Expert Systems with Applications: https://www.sciencedirect.com/journal/expert-systems-with-applications/publish/guide-for-authors
- IJETHE: https://link.springer.com/journal/41239/submission-guidelines
- Language Resources and Evaluation: https://link.springer.com/journal/10579/how-to-publish-with-us ; https://link.springer.com/journal/10579/submission-guidelines
- Knowledge-Based Systems: https://www.sciencedirect.com/journal/knowledge-based-systems
- Journal of Systems and Software: https://www.sciencedirect.com/journal/journal-of-systems-and-software/about/insights
- Computers and Education: AI: https://www.sciencedirect.com/journal/computers-and-education-artificial-intelligence
- IEEE Access APC: https://ieeeaccess.ieee.org/about/article-processing-charges
- PeerJ pricing: https://peerj.com/pricing
- Cambridge NLP fees: https://www.cambridge.org/core/journals/natural-language-processing/information/author-instructions/fees-and-pricing
- ACM TIST: https://dl.acm.org/journal/tist/author-guidelines ; APC list: https://libraries.acm.org/acmopen/apc-list-pricing
- SCImago examples: https://www.scimagojr.com/journalrank.php?category=1702 (AI); https://www.scimagojr.com/journalrank.php?category=3399 (E-learning); https://www.scimagojr.com/journalrank.php?category=1710 (Information Systems)
- AI policies: https://www.springernature.com/gp/policies/editorial-policies/artificial-intelligence--ai-/25428500 ; https://researcheracademy.elsevier.com/uploads/2026-06/genai_factsheet_authors_v1_updated-1.pdf
