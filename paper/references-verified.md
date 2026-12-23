# TinyRAG references — verified 23 Dec 2026

Rule applied: 2021–2026 only, max 3–4 preprints, every entry below opened at publisher/DOI/ACL Anthology/arXiv/official page (abstract read) on 23 Dec 2026. Anything not opened is marked pending, not cited.

Note on sources: `chatgpt-justification-2026-12-23.md` contains no named references (summary only), and `gemini-experiment-plan-2026-12-23.md` names none either. All suggested references checked are Claude's 10 + 2 preprints + 2 verify-pending = 14. Result: all 14 exist; none hallucinated. Two are preprints, one (EdgeRAG) is a preprint we recommend dropping, and RAGAS is in fact published (EACL 2024 demo).

## Table — suggested references checked

| Reference | Year | Venue | DOI / link | Status | Supports what (from abstract/page) |
|---|---|---|---|---|---|
| Fan, Wang, Ren & Huang, MiniRAG: A Lightweight RAG system with Small Language Models | 2026 | ACL 2026 (64th ACL, Long Papers), pp. 37121–37144, July 2026, San Diego | 10.18653/v1/2026.acl-long.1721 | Verified, published (July 2026 is past as of Dec 2026, not future-dated) | SLMs degrade in standard RAG; graph indexing + topology retrieval matches LLM-based RAG at 25% storage — direct competitor to any lightweight-RAG novelty claim. |
| Tyndall, Wagner, Gayheart, Some & Langhals, Feasibility Evaluation of Secure Offline LLMs with RAG for CPU-Only Inference | 2025 | Information 16(9), 744 (28 Aug 2025) | 10.3390/info16090744 | Verified, published | Four open-weight models + LocalGPT on consumer laptop (i7-8650U, 16 GB) and workstation, textbook QA/summarisation; CPU-only offline RAG viable for factual QA; quantization/hardware affected response time more than quality. Kills any first/feasibility claim. |
| Yu, Liu, Denny, Bergen & Liut, Integrating Small Language Models with RAG in Computing Education | 2025 | SIGCSE TS 2025, pp. 1302–1308 | 10.1145/3641554.3701844 | Verified, published (ACM page blocked fetch; verified via official SIGCSE 2025 programme page + dblp) | Local SLM+RAG deployed to 250+ CS1 students, ~2,000 questions; privacy/scalability/feasibility and accuracy–context–time "Impossible Triangle". Real-student education evidence we do not have. |
| Li, Wang, Wang, Hung, Xie & Wang, Retrieval-augmented generation for educational application: A systematic survey | 2025 | Computers and Education: Artificial Intelligence 8, 100417 (June 2025) | 10.1016/j.caeai.2025.100417 | Verified, published | Survey of RAG in education (51 studies per highlights): hallucination/static knowledge problem, retriever/generation optimisation, challenges incl. computational cost. Education framing + cost challenge. |
| Kamalloo, Dziri, Clarke & Rafiei, Evaluating Open-Domain QA in the Era of LLMs | 2023 | ACL 2023, pp. 5591–5606 | 10.18653/v1/2023.acl-long.307 | Verified, published | Lexical matching underestimates generative QA; >50% of lexical failures are semantically equivalent answers; no substitute for human evaluation. Justifies human rating + EM caveat. |
| Cuconasu et al., The Power of Noise: Redefining Retrieval for RAG Systems | 2024 | SIGIR 2024 | 10.1145/3626772.3657834 | Verified, published (ACM blocked fetch; verified via ACM search record + authors' PDF) | High-scoring non-answer passages hurt LLM accuracy; random documents can improve accuracy up to 35%; passage relevance/position/number matter. Justifies random-passage control and top-k care. |
| Chen, Lin, Han & Sun, Benchmarking LLMs in Retrieval-Augmented Generation (RGB) | 2024 | AAAI 2024, 38(16) | 10.1609/aaai.v38i16.29728 | Verified, published (AAAI page blocked; verified via arXiv version + Crossref DOI match) | RGB benchmark: noise robustness, negative rejection, information integration, counterfactual robustness; LLMs struggle with rejection/integration/false info. Error-analysis taxonomy support. |
| Qu, Tu & Bao, Is Semantic Chunking Worth the Computational Cost? | 2025 | Findings of NAACL 2025, pp. 2155–2177 | 10.18653/v1/2025.findings-naacl.114 | Verified, published | Semantic chunking costs not justified by consistent gains over fixed-size chunking across retrieval/evidence/generation tasks. Supports our fixed-size chunking choice. |
| Thakur, Reimers, Rücklé, Srivastava & Gurevych, BEIR | 2021 | NeurIPS 2021 Datasets and Benchmarks Track | arXiv:2104.08663 | Verified, published | 18-dataset heterogeneous IR benchmark; BM25 is a robust baseline, dense models efficient but often underperform OOD. Supports BM25 baseline + second-dataset plan. |
| ITU, Measuring Digital Development: Facts and Figures 2025 | 2025 | ITU report (official page opened) | https://www.itu.int/itu-d/reports/statistics/facts-figures-2025/ | Verified, report | Almost three-quarters of world online; 2.2 billion remain offline, mostly low/middle-income countries; affordability gaps persist. Connectivity motivation only — does not support learner-benefit claims. |
| Baturova et al., Little Brains, Big Feats: Exploring Compact Language Models | 2026 | arXiv preprint, 29 Jun 2026 | arXiv:2606.30062 | Verified exists, PREPRINT (1 of max 3–4) | Small models in RAG generation stage; on-device RAG without GPU in reasonable time. Closest preprint competitor; cite as preprint only. |
| Ben Allal et al., SmolLM2: When Smol Goes Big | 2025 | arXiv preprint, 4 Feb 2025 | arXiv:2502.02737 | Verified exists, PREPRINT (2 of max 3–4) | SmolLM2 1.7B, ~11T tokens overtrained, beats Qwen2.5-1.5B and Llama3.2-1B per authors. Our generator's source; must cite. |
| Seemakhupt, Liu & Khan, EdgeRAG: Online-Indexed RAG for Edge Devices | 2024 | arXiv preprint, 30 Dec 2024 | arXiv:2412.21023 | Verified exists, PREPRINT — recommend DROP from final list | Embedding pruning/on-demand embeddings for edge memory limits, BEIR latency gains. Real but spends a preprint slot on index-memory, not our bottleneck. |
| Es, James, Espinosa-Anke & Schockaert, RAGAS: Automated Evaluation of RAG | 2024 | EACL 2024 System Demonstrations | 10.18653/v1/2024.eacl-demo.16 | Verified, PUBLISHED (not merely preprint) | Reference-free faithfulness/answer-relevance/context-relevance metrics without ground-truth annotations. Optional auxiliary evaluation; note LLM-judge limits (Kamalloo). |

## Additional verified references added (7)

| Reference | Year | Venue | DOI / link | Status | Supports what |
|---|---|---|---|---|---|
| Fan et al., A Survey on RAG Meeting LLMs | 2024 | KDD 2024, pp. 6491–6501 | 10.1145/3637528.3671470 | Verified, published | RAG architectures/training/applications survey; hallucination + outdated knowledge motivation. In-range foundation citation instead of Lewis 2020. |
| Izacard & Grave, Leveraging Passage Retrieval with Generative Models for Open Domain QA | 2021 | EACL 2021, pp. 874–880 | 10.18653/v1/2021.eacl-main.74 | Verified, published | Generative reader + retrieved passages; performance improves with more passages; evidence aggregation. Top-k justification. |
| Luo et al., Choose Your QA Model Wisely: Generative vs Extractive Readers | 2022 | SpaNLP Workshop 2022, pp. 7–22 | 10.18653/v1/2022.spanlp-1.2 | Verified, published (workshop) | Extractive better in short context + OOD; generative better in long context. Direct support for extractive-baseline experiment and its likely outcome on short SQuAD passages. |
| Liu et al., Lost in the Middle | 2024 | TACL 12, 157–173 | 10.1162/tacl_a_00638 | Verified, published | Performance degrades when relevant info is mid-context; retrieval success ≠ evidence use. Evidence-utilisation framing. |
| Frantar, Ashkboos, Hoefler & Alistarh, GPTQ | 2023 | ICLR 2023 | arXiv:2210.17323 | Verified, published | One-shot 3–4 bit weight quantization, negligible accuracy loss at scale. Quantization experiment grounding. |
| Lin et al., AWQ: Activation-aware Weight Quantization | 2024 | MLSys 2024 (Best Paper) | arXiv:2306.00978 | Verified, published | Low-bit weight-only quantization for on-device LLMs; protecting 1% salient weights cuts error. On-device quantization grounding. |
| Henkel, Levonian, Li & Postle, RAG to Improve Math QA | 2024 | EDM 2024 (short paper) | 10.5281/zenodo.12729824 | Verified, published | Real student questions + textbook RAG; humans prefer RAG answers unless too grounded. Course-material/human-rating design support. |

## Pre-2021 problem (flagged, not in final list)
- Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, NeurIPS 2020 — the original RAG paper, outside 2021–2026 rule.
- Rajpurkar et al. (2016), SQuAD, EMNLP 2016 — our dataset's source paper, outside rule.
- Also outside rule if needed later: Sentence-BERT/MiniLM embedder sources (2019–2020) — not verified in this lane, do not cite yet.
Recommendation: ask Hasnain for a narrow exception for Lewis 2020 + Rajpurkar 2016 only (dataset/method origin citations reviewers expect), or cite Fan et al. 2024 survey + describe SQuAD without its origin citation. Do not silently include pre-2021.


## Expansion 23 Dec 2026 (user decision: ~32-35 total, 2021-2026 ONLY)

User confirmed: no Lewis et al. (2020), no Rajpurkar et al. (2016) in the final list. RAG origin context is cited through in-range surveys (Fan et al., 2024, KDD; Mialon et al. was checked but not added to avoid survey padding). SQuAD/QA benchmark context is cited through Rogers et al. (2023), whose taxonomy explicitly classifies SQuAD as an extractive QA dataset; the paper text should name SQuAD v1.1 dev as the dataset used and cite Rogers et al. for its format/place among QA resources, without claiming Rogers as the dataset's origin paper. That is honest and possible within 2021-2026; reviewers may still expect the 2016 origin citation, which is a known trade-off of the user's rule, flagged here.

15 additional references added, all published 2021-2026, no new preprints (preprint count stays 2). Each opened at publisher/ACL Anthology/proceedings/official page with abstract read on 23 Dec 2026.

| Reference | Year | Venue | DOI / link | Supports what | Paper section |
|---|---|---|---|---|---|
| Asai, Wu, Wang, Sil & Hajishirzi, Self-RAG | 2024 | ICLR 2024 | proceedings.iclr.cc paper 25f7be9694d7b32d5cc670927b8091e1 | Indiscriminate fixed-number retrieval can hurt; adaptive retrieval + critique improves factuality. Contrast: our fixed top-1 design and its limits. | Related Work: RAG evaluation / evidence utilisation; Discussion |
| Bowman & Dahl, What Will it Take to Fix Benchmarking in NLU? | 2021 | NAACL 2021, 4843-4855 | 10.18653/v1/2021.naacl-main.385 | Benchmarks need validity, reliable annotation, statistical power; high scores can hide unreliable systems. | Threats to Validity / benchmark criticism |
| Dettmers, Lewis, Belkada & Zettlemoyer, LLM.int8() | 2022 | NeurIPS 2022 | arXiv:2208.07339 (published NeurIPS 2022) | Int8 cuts inference memory by half retaining full-precision performance at scale. 8-bit quantization grounding (note: GPU-origin method; our CPU GGUF test is separate). | Related Work: quantization/efficiency |
| Ji et al., Survey of Hallucination in Natural Language Generation | 2023 | ACM Computing Surveys 55(12), Article 248 | 10.1145/3571730 | Hallucination definitions (intrinsic/extrinsic), metrics, mitigation incl. generative QA. | Introduction justification; Error Analysis taxonomy |
| Jiang et al., Active Retrieval Augmented Generation (FLARE) | 2023 | EMNLP 2023, 7969-7992 | 10.18653/v1/2023.emnlp-main.495 | One-shot retrieve-and-generate is limiting; active retrieval during generation helps long-form tasks. Bounds our single-retrieval design. | Related Work: RAG evaluation; Limitations |
| Rogers, Gardner & Augenstein, QA Dataset Explosion | 2023 | ACM Computing Surveys 55(10), Article 197 | 10.1145/3560260 | Taxonomy of QA/reading-comprehension resources; SQuAD classified as extractive span QA. In-range SQuAD/QA context citation. | Experimental Design (dataset); Related Work: extractive vs generative QA |
| Ru et al., RAGChecker | 2024 | NeurIPS 2024 Datasets and Benchmarks | proceedings.neurips.cc hash 27245589131d17368cccdfa990cbf16e | Fine-grained diagnostic metrics for retriever and generator modules; better correlation with human judgements. | Related Work: RAG evaluation; Error Analysis |
| Saad-Falcon, Khattab, Potts & Zaharia, ARES | 2024 | NAACL 2024, 338-354 | 10.18653/v1/2024.naacl-long.20 | Context relevance / answer faithfulness / answer relevance with lightweight judges + few hundred human annotations. | Related Work: RAG evaluation; human-rating design |
| Santhanam, Khattab, Saad-Falcon, Potts & Zaharia, ColBERTv2 | 2022 | NAACL 2022, 3715-3734 | 10.18653/v1/2022.naacl-main.272 | Late-interaction retrieval quality vs space footprint (6-10x reduction). Retriever design-space contrast to single-vector MiniLM/BM25. | Related Work: retrieval/chunking |
| Shi et al., REPLUG | 2024 | NAACL 2024, 8371-8384 | 10.18653/v1/2024.naacl-long.463 | Frozen black-box LM + tuneable retriever plug-in. Matches our no-fine-tuning, frozen-generator setup. | Related Work: small LMs/local inference; System Design |
| UNESCO, Global Education Monitoring Report 2023: Technology in Education | 2023 | UNESCO report | 10.54676/UZQV8501 | Digital technology access/benefit unequal by income and community; disadvantaged learners typically denied benefit; evidence on impact mixed. | Introduction justification; digital equity/access (motivation only) |
| Wang, F. et al., A Comprehensive Survey of Small Language Models | 2025 | ACM Transactions on Intelligent Systems and Technology 16(6), Article 145 | 10.1145/3768165 | SLMs favoured for low latency, cost, privacy, resource-limited and edge settings vs cloud LLMs. | Introduction justification; Related Work: small LMs/local inference, CPU/edge deployment |
| Wang, X. et al., Searching for Best Practices in RAG | 2024 | EMNLP 2024, 17716-17736 | 10.18653/v1/2024.emnlp-main.981 | RAG module choices (chunking, embedding, reranking etc.) trade performance vs efficiency/response time. | Related Work: retrieval/chunking; Experimental Design choices |
| Xiao et al., SmoothQuant | 2023 | ICML 2023, PMLR 202, 38087-38099 | proceedings.mlr.press/v202/xiao23c.html | W8A8 post-training quantization, up to 1.56x speedup and 2x memory reduction, negligible accuracy loss. | Related Work: quantization/efficiency |
| Xiong et al., ANCE | 2021 | ICLR 2021 | openreview.net/forum?id=zeFrfgyZln | Dense retrieval often underperforms sparse word-based retrieval without hard-negative training. Explains BM25 beating MiniLM here. | Related Work: retrieval/chunking; Discussion of BM25 result |

Checked but NOT added (no padding): Trivedi et al. IRCoT (ACL 2023, multi-step QA, off our single-hop design), Mialon et al. Augmented LMs survey (TMLR 2023, overlaps Fan et al. 2024), Gao et al. RAG survey (arXiv only, would spend a preprint slot).

## Section mapping (all 35)

| Paper section | References |
|---|---|
| Introduction justification | Fan et al. 2024 (KDD survey); Ji et al. 2023; Wang, F. et al. 2025; UNESCO 2023; ITU 2025; Li et al. 2025 |
| Related Work: RAG evaluation | Chen et al. 2024; Es et al. 2024; Saad-Falcon et al. 2024; Ru et al. 2024; Kamalloo et al. 2023; Asai et al. 2024; Jiang et al. 2023 |
| Related Work: small LMs / local inference | Ben Allal et al. 2025 [preprint]; Baturova et al. 2026 [preprint]; Fan et al. 2026 MiniRAG; Wang, F. et al. 2025; Shi et al. 2024 |
| Related Work: CPU/edge deployment | Tyndall et al. 2025; Yu et al. 2025; Wang, F. et al. 2025 |
| Related Work: extractive vs generative QA | Luo et al. 2022; Izacard & Grave 2021; Rogers et al. 2023 |
| Related Work: retrieval/chunking | Thakur et al. 2021 BEIR; Qu et al. 2025; Cuconasu et al. 2024; Liu et al. 2024; Xiong et al. 2021; Santhanam et al. 2022; Wang, X. et al. 2024 |
| Related Work: quantization/efficiency | Frantar et al. 2023 GPTQ; Lin et al. 2024 AWQ; Dettmers et al. 2022; Xiao et al. 2023 |
| Related Work: RAG in education | Li et al. 2025; Yu et al. 2025; Henkel et al. 2024 |
| Digital equity/access | ITU 2025; UNESCO 2023 |
| Hallucination/faithfulness | Ji et al. 2023; Chen et al. 2024; Es et al. 2024; Saad-Falcon et al. 2024 |
| Benchmark criticism / validity | Bowman & Dahl 2021; Kamalloo et al. 2023; Rogers et al. 2023; Thakur et al. 2021 |

## Clean final reference list (APA-ish, paste-ready; 35 entries, 2 preprints, all 2021-2026)

Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. International Conference on Learning Representations.

Baturova, D., Bruches, E., Chernov, I., Derunets, R., Fomin, A., & Kostin, A. (2026). Little brains, big feats: Exploring compact language models. arXiv:2606.30062. [Preprint]

Ben Allal, L., Lozhkov, A., Bakouch, E., Blázquez, G. M., Penedo, G., Tunstall, L., et al. (2025). SmolLM2: When Smol goes big — Data-centric training of a small language model. arXiv:2502.02737. [Preprint]

Bowman, S. R., & Dahl, G. E. (2021). What will it take to fix benchmarking in natural language understanding? Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, 4843–4855. https://doi.org/10.18653/v1/2021.naacl-main.385

Chen, J., Lin, H., Han, X., & Sun, L. (2024). Benchmarking large language models in retrieval-augmented generation. Proceedings of the AAAI Conference on Artificial Intelligence, 38(16). https://doi.org/10.1609/aaai.v38i16.29728

Cuconasu, F., Trappolini, G., Siciliano, F., Filice, S., Campagnano, C., Maarek, Y., Tonellotto, N., & Silvestri, F. (2024). The power of noise: Redefining retrieval for RAG systems. Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval. https://doi.org/10.1145/3626772.3657834

Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit matrix multiplication for transformers at scale. Advances in Neural Information Processing Systems 35 (NeurIPS 2022). arXiv:2208.07339

Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated evaluation of retrieval augmented generation. Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations. https://doi.org/10.18653/v1/2024.eacl-demo.16

Fan, T., Wang, J., Ren, X., & Huang, C. (2026). MiniRAG: A lightweight RAG system with small language models. Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 37121–37144. https://doi.org/10.18653/v1/2026.acl-long.1721

Fan, W., Ding, Y., Ning, L., Wang, S., Li, H., Yin, D., Chua, T.-S., & Li, Q. (2024). A survey on RAG meeting LLMs: Towards retrieval-augmented large language models. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 6491–6501. https://doi.org/10.1145/3637528.3671470

Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate post-training quantization for generative pre-trained transformers. International Conference on Learning Representations. arXiv:2210.17323

Henkel, O., Levonian, Z., Li, C., & Postle, M. (2024). Retrieval-augmented generation to improve math question-answering: Trade-offs between groundedness and human preference. Proceedings of the 17th International Conference on Educational Data Mining. https://doi.org/10.5281/zenodo.12729824

International Telecommunication Union. (2025). Measuring digital development: Facts and figures 2025. https://www.itu.int/itu-d/reports/statistics/facts-figures-2025/

Izacard, G., & Grave, E. (2021). Leveraging passage retrieval with generative models for open domain question answering. Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume, 874–880. https://doi.org/10.18653/v1/2021.eacl-main.74

Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A., & Fung, P. (2023). Survey of hallucination in natural language generation. ACM Computing Surveys, 55(12), Article 248. https://doi.org/10.1145/3571730

Jiang, Z., Xu, F. F., Gao, L., Sun, Z., Liu, Q., Dwivedi-Yu, J., Yang, Y., Callan, J., & Neubig, G. (2023). Active retrieval augmented generation. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 7969–7992. https://doi.org/10.18653/v1/2023.emnlp-main.495

Kamalloo, E., Dziri, N., Clarke, C., & Rafiei, D. (2023). Evaluating open-domain question answering in the era of large language models. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 5591–5606. https://doi.org/10.18653/v1/2023.acl-long.307

Li, Z., Wang, Z., Wang, W., Hung, K., Xie, H., & Wang, F. L. (2025). Retrieval-augmented generation for educational application: A systematic survey. Computers and Education: Artificial Intelligence, 8, Article 100417. https://doi.org/10.1016/j.caeai.2025.100417

Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. Proceedings of the 7th MLSys Conference. arXiv:2306.00978

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. Transactions of the Association for Computational Linguistics, 12, 157–173. https://doi.org/10.1162/tacl_a_00638

Luo, M., Hashimoto, K., Yavuz, S., Liu, Z., Baral, C., & Zhou, Y. (2022). Choose your QA model wisely: A systematic study of generative and extractive readers for question answering. Proceedings of the 1st Workshop on Semiparametric Methods in NLP, 7–22. https://doi.org/10.18653/v1/2022.spanlp-1.2

Qu, R., Tu, R., & Bao, F. S. (2025). Is semantic chunking worth the computational cost? Findings of the Association for Computational Linguistics: NAACL 2025, 2155–2177. https://doi.org/10.18653/v1/2025.findings-naacl.114

Rogers, A., Gardner, M., & Augenstein, I. (2023). QA dataset explosion: A taxonomy of NLP resources for question answering and reading comprehension. ACM Computing Surveys, 55(10), Article 197. https://doi.org/10.1145/3560260

Ru, D., Qiu, L., Hu, X., Zhang, T., Shi, P., Chang, S., Cheng, J., Wang, C., Sun, S., Li, H., Zhang, Z., Wang, B., Jiang, J., He, T., Wang, Z., Liu, P., Zhang, Y., & Zhang, Z. (2024). RAGChecker: A fine-grained framework for diagnosing retrieval-augmented generation. NeurIPS 2024 Datasets and Benchmarks Track.

Saad-Falcon, J., Khattab, O., Potts, C., & Zaharia, M. (2024). ARES: An automated evaluation framework for retrieval-augmented generation systems. Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), 338–354. https://doi.org/10.18653/v1/2024.naacl-long.20

Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2022). ColBERTv2: Effective and efficient retrieval via lightweight late interaction. Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, 3715–3734. https://doi.org/10.18653/v1/2022.naacl-main.272

Shi, W., Min, S., Yasunaga, M., Seo, M., James, R., Lewis, M., Zettlemoyer, L., & Yih, W. (2024). REPLUG: Retrieval-augmented black-box language models. Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), 8371–8384. https://doi.org/10.18653/v1/2024.naacl-long.463

Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. NeurIPS 2021 Datasets and Benchmarks Track. arXiv:2104.08663

Tyndall, E., Wagner, T., Gayheart, C., Some, A., & Langhals, B. (2025). Feasibility evaluation of secure offline large language models with retrieval-augmented generation for CPU-only inference. Information, 16(9), Article 744. https://doi.org/10.3390/info16090744

UNESCO. (2023). Global education monitoring report 2023: Technology in education: A tool on whose terms? UNESCO. https://doi.org/10.54676/UZQV8501

Wang, F., Zhang, Z., Zhang, X., Wu, Z., Mo, T., Lu, Q., Wang, W., Li, R., Xu, J., Tang, X., He, Q., Ma, Y., Huang, M., & Wang, S. (2025). A comprehensive survey of small language models in the era of large language models: Techniques, enhancements, applications, collaboration with LLMs, and trustworthiness. ACM Transactions on Intelligent Systems and Technology, 16(6), Article 145. https://doi.org/10.1145/3768165

Wang, X., Wang, Z., Gao, X., Zhang, F., Wu, Y., Xu, Z., Shi, T., Wang, Z., Li, S., Qian, Q., Yin, R., Lv, C., Zheng, X., & Huang, X. (2024). Searching for best practices in retrieval-augmented generation. Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, 17716–17736. https://doi.org/10.18653/v1/2024.emnlp-main.981

Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). SmoothQuant: Accurate and efficient post-training quantization for large language models. Proceedings of the 40th International Conference on Machine Learning, PMLR 202, 38087–38099.

Xiong, L., Xiong, C., Li, Y., Tang, K.-F., Liu, J., Bennett, P. N., Ahmed, J., & Overwijk, A. (2021). Approximate nearest neighbor negative contrastive learning for dense text retrieval. International Conference on Learning Representations.

Yu, Z., Liu, S., Denny, P., Bergen, A., & Liut, M. (2025). Integrating small language models with retrieval-augmented generation in computing education: Key takeaways, setup, and practical insights. Proceedings of the 56th ACM Technical Symposium on Computer Science Education (Vol. 1), 1302–1308. https://doi.org/10.1145/3641554.3701844

## Rejected / held list with reasons
- EdgeRAG (Seemakhupt et al., 2024, arXiv:2412.21023): exists, but preprint and off-bottleneck (index memory); dropped to keep preprint count at 2.
- Lewis et al. (2020) RAG original and Rajpurkar et al. (2016) SQuAD: real and normally expected, but pre-2021; user decided 23 Dec 2026: NOT included, 2021-2026 only. In-range substitutes: Fan et al. (2024) survey for RAG context, Rogers et al. (2023) for SQuAD/QA context.
- ChatGPT-lane references: none named in the saved file, so nothing to verify; status pending if parent supplies the thread's list.
- No suggested reference was found non-existent, misattributed, or future-dated. MiniRAG ACL July 2026 and Baturova June 2026 are both in the past relative to 23 Dec 2026.
- Caveat: Yu et al., Cuconasu et al., and Chen et al. publisher pages blocked automated fetch (403/access-denied); each was verified via official programme/ACM record/authors' PDF/arXiv + DOI match instead. Abstracts were read in every case.
