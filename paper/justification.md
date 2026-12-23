# TinyRAG justification brief + Introduction draft — 23 Dec 2026

Sources: chatgpt-justification-2026-12-23.md, claude-critique-2026-12-23.md,
experiment-audit-2026-12-23.md, references-verified-2026-12-23.md.
Citations below are author–year only and every one is in the verified
reference file. No new citation is introduced. Numbers are verified
existing numbers only; anything from experiments not yet run is a
[result placeholder].

Working title (from ChatGPT lane): "When Is Generation Worth Its Cost?
An Empirical Evaluation of Retrieval-Augmented Question Answering on
CPU-Only Hardware". Paper type: empirical evaluation of
resource-constrained question answering. Not an architecture-novelty
paper, and no first/feasibility claim anywhere.

---

## Part 1 — Justification brief for the Introduction

### 1. The problem in real life

A learner who wants to ask questions about their own documents —
lecture notes, a textbook chapter, course readings — usually has an
ordinary laptop and nothing else. There is no graphics card. The
internet connection may be slow, shared, or absent for stretches of
the day, and a paid inference API is a recurring cost that many
students cannot carry. Sending personal or course documents to a
cloud service also raises a privacy question that a local system
simply does not have: if nothing leaves the machine, there is
nothing to leak. The connectivity side of this is not a small
corner case. The ITU (2025) reports that about 2.2 billion people
remain offline, mostly in low- and middle-income countries, and
that affordability gaps persist even where coverage exists. So the
practical question is not whether a large cloud model can answer
questions about documents. It is what a student can run, today, on
the machine already on their desk — and whether what they can run
is actually worth running.

International students sit inside this picture as a motivating
population: they often study away from home infrastructure, on
personal laptops, sometimes in a second language. That is a reason
to care about the problem. It is not evidence about them, and this
paper makes no claim about their outcomes (see honest bounds).

### 2. What prior work has already proved — so we do not claim it

CPU-only, offline retrieval-augmented generation on consumer
hardware is already established. Tyndall et al. (2025) evaluated
secure offline LLMs with RAG for CPU-only inference on a consumer
laptop with 16 GB of RAM, using textbook material, and found it
viable for factual question answering. Small language models with
RAG have also been deployed in real teaching: Yu et al. (2025)
report a local SLM–RAG system used by more than 250 introductory
computing students, and they describe an accuracy–context–time
trade-off they call the "Impossible Triangle". Lightweight RAG
with small models is an active design space, not an empty one
(Fan et al., 2026; Baturova et al., 2026). Surveys already map
RAG architectures and applications (Fan et al., 2024) and RAG in
education specifically, including computational cost as an open
challenge (Li et al., 2025).

So three claims are closed to us, and the paper will not make
them: that CPU-only RAG is new, that offline RAG on a laptop is
new, and that small-model RAG for learners is new. Retrieval
beating no retrieval is also not a finding; it is the expected
direction, and our own numbers only confirm it on our setup
(Exact Match 37.2% with retrieval against 5.4% without). A paper
that stops there tells a practitioner nothing they can act on.

### 3. The precise gap

What is not settled is a decision question. A practitioner
building a local question-answering tool on a CPU-only laptop must
choose components, and each choice costs memory, time, or
complexity. Four specific uncertainties drive this study.

First, component necessity. Generation is the expensive part of
the pipeline. A small generative model loaded in FP32 occupies
roughly 6.8 GB of weights before anything else runs, and in our
existing run it took a mean of 10.98 seconds per question against
7.55 seconds for the same model without retrieved context. But
for factual questions whose answers sit explicitly in a document,
generation may not be needed at all: a lightweight extractive
reader copies the answer span instead of writing it. Luo et al.
(2022) found extractive readers stronger in short-context and
out-of-domain settings, and generative readers stronger with long
context. Which side of that line a CPU-only laptop system falls
on, under matched retrieval and hardware, is an empirical
question — and the answer decides whether the 1.7B-parameter
generator earns its place. The same necessity question applies
one stage earlier. In our audit, plain BM25 retrieval beat the
dense MiniLM retriever on our corpus (Recall@1 84.2% against
80.2%; whole-passage BM25 reached 86.6%). If a decades-old sparse
method retrieves better here, the dense embedder also has to
justify itself, or the paper has to explain where it does and
does not help. Thakur et al. (2021) make the same point at
benchmark scale: BM25 is a robust baseline and dense models often
underperform out of domain.

Second, evidence utilisation. Retrieval success and answer
quality are different things, and our numbers show a wide gap
between them. Recall@5 was 95.2%, yet Exact Match was only
37.2%. Part of that gap is structural and must be stated plainly:
the generator received only the top-1 chunk, so Recall@5 and
Recall@10 describe retrieval headroom that never reached the
model. Even at top-1, where Recall@1 was 80.2%, the exact-match
rate on retrieval hits can only be bounded from our aggregate
results, somewhere between 21.7% and 46.4% — the per-question
records needed to pin it down were not retained. The literature
warns against reading this gap naively. Liu et al. (2024) show
that where relevant information sits in the context changes
whether a model uses it. Cuconasu et al. (2024) show that
high-scoring but non-answering passages can actively hurt
accuracy, which is why a random-passage control belongs in the
design. Kamalloo et al. (2023) show that lexical metrics such as
Exact Match underestimate generative answers, with more than
half of lexical failures in their study being semantically
equivalent answers — so some of our 37.2% gap is measurement,
not failure. Separating these causes — retrieval miss, context
construction, evidence misuse, metric strictness — is what tells
a practitioner where to spend effort next. Chen et al. (2024)
similarly argue that RAG systems need testing for noise
robustness and rejection, not only headline accuracy.

Third, corpus difficulty. Our corpus was closed and small: 447
passages for 500 questions, built from the passages the sampled
questions came from. Retrieval over 447 passages is a much easier
task than retrieval over a real document collection with
distractors. Whether the retrieval numbers, and the BM25-versus-
dense ordering, survive a larger and harder corpus is unknown.
Chunking interacts with this too: 83.9% of our passages were
short enough never to split at the chosen 1,024-character chunk
size, so the chunk-size comparison was largely a split-versus-
no-split comparison, and the embedder silently truncates inputs
beyond 256 word pieces. Qu et al. (2025) find that fancier
chunking often does not repay its computational cost, which
supports keeping chunking simple — but simple still has to be
measured honestly.

Fourth, resource truth. A low-resource claim needs low-resource
measurements. Our earlier memory figure recorded system-wide
available RAM, which says nothing about the process footprint,
and it will be replaced, not defended. What a practitioner needs
is peak process memory, index size, and latency broken down by
stage with median and tail values, for each configuration,
including quantised variants. Quantisation is the obvious lever:
GPTQ (Frantar et al., 2023) and AWQ (Lin et al., 2024) both
report low-bit weight quantisation with small accuracy loss, and
Tyndall et al. (2025) found quantisation and hardware moved
response time more than answer quality. Whether that holds for
our generator on our laptop, and at what quality cost, is part of
the decision evidence.

### 4. Why now

Two things have changed recently enough to make this question
worth asking in this form. Small instruction-tuned models have
become genuinely usable: SmolLM2-1.7B-Instruct (Ben Allal et al.,
2025), the generator used here, is reported by its authors to
outperform comparable 1–1.5B models after training on roughly
11 trillion tokens. Lightweight embedding models are similarly
mature, so a full retrieval-plus-generation pipeline now fits on
an ordinary laptop with no server and no API key. That
combination moves the bottleneck. Feasibility is no longer the
interesting question; component choice under a fixed hardware
budget is. At the same time, the field's own evaluation practice
is shifting from headline accuracy toward robustness, faithfulness
and cost (Chen et al., 2024; Es et al., 2024; Kamalloo et al.,
2023), so a careful cost–quality study is timely rather than
late. Izacard and Grave (2021) established early that generative
readers improve as more retrieved passages are supplied; whether
a small CPU-bound generator can exploit that headroom, given
prompt length and latency, is exactly the kind of follow-up that
only becomes askable once the components fit on the desk.

### 5. Who benefits, and how

The direct beneficiaries are people deciding what to build or
deploy on constrained hardware: a student or teacher setting up a
local study assistant over course documents, a developer choosing
between a sparse retriever, a dense retriever, an extractive
reader and a small generator, or a researcher who needs a
reproducible CPU-only reference point. What they get from this
study is not a new architecture. It is measured evidence about
where quality comes from in such a pipeline, what each component
costs in seconds and gigabytes, and which low-cost change helps
most. If generation turns out to add little over extraction on
this hardware, that is a useful, money-saving result. If it adds
a lot, the size of the gain against its cost is the result.
Either way the practitioner can decide with numbers instead of
assumptions. Learners are the motivating end users, and
education-facing RAG is a real and growing application area
(Li et al., 2025; Yu et al., 2025; Henkel et al., 2024); the
benefit claimed here, however, is decision evidence for the
people who build tools for them, not a measured learning gain.

### 6. What the study delivers, regardless of outcome

The study is designed so that every outcome is informative. It
will deliver: a component-by-component comparison under one
hardware constraint (dense retrieval, BM25, extractive reader,
generative reader, gold-passage upper bound, random-passage
floor, no-retrieval baseline); a decomposition of the
recall–accuracy gap into retrieval, context and generation
causes, with hand-coded failure categories; retrieval and answer
quality as corpus difficulty grows beyond the closed 447-passage
set; and a quality–cost profile — Exact Match and Token F1
against end-to-end latency and peak process memory — across
unquantised and quantised configurations. Sample identifiers,
prompts, decoding settings and pinned model revisions will be
published so the numbers can be checked and reused. None of
these deliverables depends on TinyRAG "winning". A result in
which BM25 plus an extractive reader matches the generative
pipeline at a fraction of the memory would be one of the most
useful outcomes the study could produce, and the paper is framed
to report it as such if that is what the data show.

### 7. Research questions

- RQ1. How do retrieval strategy, chunk size and corpus
  difficulty affect recovery of answer-bearing evidence under
  CPU-only execution on consumer hardware?
- RQ2. How much does a small generative model improve answer
  quality over a lightweight extractive reader when both receive
  comparable retrieved evidence, and where does answer recovery
  fail when retrieval succeeds?
- RQ3. How do answer quality, end-to-end latency and peak
  process memory trade off across local question-answering
  configurations, including quantised and unquantised generation?

Each question has a useful answer even if it goes against the
original design choices.

### 8. Contributions, each tied to evidence

- C1. Retrieval robustness under constraint: how retrieval
  effectiveness changes with chunk size, retrieval strategy
  (dense against BM25) and increasing corpus difficulty on fixed
  CPU hardware. Evidence: Table 5 (retrieval results) and the
  corpus-scaling figure [figure number placeholder].
- C2. Evidence utilisation and reader selection: whether
  small-model generation improves answer quality over an
  extractive reader under comparable evidence, bounded by
  gold-passage and random-passage controls, with the
  recall–accuracy gap decomposed by retrieval hit/miss and
  hand-coded failure categories. Evidence: Table 6 (answer
  quality by configuration) and Table 8 (error analysis).
- C3. Computational trade-offs: the relationship between answer
  quality, end-to-end latency and peak process memory across
  extractive, unquantised and quantised configurations, measured
  at process level. Evidence: Table 7 (resource profile) and
  Figure 6 (quality–cost comparison).

These are proposed contributions. Each becomes a completed
contribution only when its table or figure exists with measured
numbers; the Introduction must not present them as done before
the experiments are run.

### 9. Honest bounds

- No student-benefit, learning-gain or classroom-effectiveness
  claim. The evaluation uses SQuAD validation questions over a
  closed passage corpus, not course material and not learners.
  Henkel et al. (2024) and Yu et al. (2025) show what
  education-facing evidence looks like — real student questions,
  human preference, deployment at scale — and this study does
  not have it yet. International students and low-resource
  learners appear as motivation only. If a course-material
  evaluation with student-written questions and human rating is
  added, claims can widen to match it; until then they do not.
- No first, novel-architecture or feasibility claim (Tyndall
  et al., 2025; Fan et al., 2026).
- No memory-efficiency claim until peak process memory replaces
  the available-RAM figure.
- No generalisation claim beyond the tested dataset, models and
  one laptop until a second dataset, additional generators or
  additional hardware are evaluated.
- Exact Match is reported with its known strictness for
  generative answers (Kamalloo et al., 2023), alongside Token F1
  and, where feasible, human judgement.
- GPU-run experiments, if any are used for speed (for example
  quantisation sweeps or a second dataset), are labelled GPU and
  never presented as CPU results. CPU latency and memory claims
  come only from CPU runs.

---

## Part 2 — Draft Introduction (5 paragraphs)

Notes for adaptation into the Doc: natural academic tone, easy
English, no big claims. [Result placeholders] mark where new
experiment numbers will go; do not fill them from expectation.
Existing verified numbers are used as-is. Citations are
author–year from the verified reference file only.

### Paragraph 1 — The practical problem

Access to a language model is not the same as access to a
practical question-answering system. A learner who wants to ask
questions about their own lecture notes or textbook usually has
an ordinary laptop, no graphics card, an internet connection that
may be slow or unreliable, and no budget for a paid inference
service. Connectivity alone excludes many potential users: the
ITU (2025) estimates that about 2.2 billion people remain
offline, mostly in low- and middle-income countries. There is
also a privacy difference. A system that runs entirely on the
learner's own machine never sends their documents anywhere.
Retrieval-augmented generation (RAG), in which a retriever first
finds relevant passages and a language model then answers from
them, is an attractive design for this setting because the
answers can be grounded in documents the user actually has
(Fan et al., 2024). The question this paper asks is narrower and,
for anyone building such a tool, more useful: on a CPU-only
consumer laptop, which parts of this pipeline earn their cost?

### Paragraph 2 — What is already known, and what is not

That the pipeline can run on such hardware is no longer in
doubt. Tyndall et al. (2025) evaluated offline RAG with CPU-only
inference on a 16 GB consumer laptop and found it viable for
factual question answering over textbook material. Small
language models with RAG have been used with real students in
computing education, where accuracy, context size and response
time pull against each other (Yu et al., 2025), and lightweight
RAG built around small models is now an active research
direction in its own right (Fan et al., 2026; Baturova et al.,
2026). Surveys of RAG in education likewise identify
computational cost as a central open challenge (Li et al.,
2025). What these studies leave open is the component-level
decision. Generation is the most expensive stage of the
pipeline, yet for factual questions with answers stated
explicitly in a document, a lightweight extractive reader that
copies the answer span may do as well; Luo et al. (2022) found
extractive readers stronger with short context and generative
readers stronger with long context. Dense retrieval, too, must
compete with a strong classical baseline, since BM25 remains
hard to beat out of domain (Thakur et al., 2021). Whether
generation, and dense retrieval, add enough value over these
simpler alternatives under a fixed laptop budget is the gap this
study addresses.

### Paragraph 3 — The recall–accuracy gap

Our starting point illustrates why the question matters. In an
initial CPU-only evaluation on 500 SQuAD validation questions
over a closed corpus of 447 passages, a dense retriever
(all-MiniLM-L6-v2) reached Recall@1 of 80.2% and Recall@5 of
95.2%, while the full system, which passed only the top-1 chunk
to a small generative model (SmolLM2-1.7B-Instruct; Ben Allal
et al., 2025), reached an Exact Match of 37.2% and a Token F1 of
0.5179, against 5.4% and 0.1205 without retrieval. Retrieval
clearly helps, but successful retrieval and a correct answer are
far from the same event, and the distance between 95.2% recall
and 37.2% exact match has several possible causes that aggregate
numbers cannot separate. The answer-bearing passage may not be
the one passed to the generator; retrieved evidence may be
present but unused, a failure mode documented for long contexts
by Liu et al. (2024); plausible but non-answering passages may
actively mislead the model (Cuconasu et al., 2024); and Exact
Match itself penalises correct answers phrased differently from
the reference (Kamalloo et al., 2023). A post-hoc audit added a
further complication: on this corpus, BM25 retrieval reached a
higher Recall@1 (84.2%) than the dense retriever. Explaining
where answer recovery actually fails, and which component is
responsible, is more valuable than another demonstration that
retrieval beats no retrieval.

### Paragraph 4 — What this study does

This paper therefore evaluates retrieval-augmented question
answering as a set of component decisions under one hardware
constraint: a CPU-only consumer laptop with 16 GB of RAM. We
compare dense retrieval against BM25, a small generative reader
against a lightweight extractive reader, and both against
gold-passage and random-passage controls that bound what
generation can achieve when retrieval is perfect or useless. We
decompose answer quality by whether retrieval succeeded, code
the failures by cause, and test how retrieval and answer
quality change as the corpus grows beyond the original closed
set of 447 passages [result placeholder: corpus-scaling
conditions and headline effect]. Because a low-resource claim
requires low-resource measurement, we profile peak process
memory and stage-wise latency for each configuration, including
quantised generation [result placeholder: quantisation quality
and memory effect], rather than relying on system-level memory
figures. Three questions organise the study. How do retrieval
strategy, chunk size and corpus difficulty affect recovery of
answer-bearing evidence (RQ1)? How much does generation improve
answer quality over extraction under comparable evidence, and
where does recovery fail (RQ2) [result placeholder: generative
versus extractive headline comparison]? And how do quality,
latency and peak memory trade off across configurations (RQ3)
[result placeholder: quality–cost headline finding]? Each
question is worth answering even if the answer goes against our
original design choices.

### Paragraph 5 — Contributions and bounds

The paper makes three contributions, each tied to measured
evidence. First, it quantifies retrieval robustness under
constraint, across chunk sizes, retrieval strategies and corpus
difficulty on fixed CPU hardware (Table 5). Second, it measures
evidence utilisation and reader selection directly: generation
against extraction under comparable evidence, bounded by oracle
and noise controls, with the recall–accuracy gap decomposed
into retrieval, context and generation causes (Tables 6 and 8).
Third, it characterises the computational trade-offs between
answer quality, end-to-end latency and peak process memory
across extractive, unquantised and quantised configurations
(Table 7 and Figure 6), so that a practitioner can choose a
configuration with the costs in view. The scope of these claims
is deliberately bounded. The evaluation uses benchmark questions
over a closed corpus on one laptop; it does not measure learning
outcomes, and learners — including international students
studying on personal laptops with limited connectivity — are the
motivation for the work, not a population we claim to have
studied. Education-facing evaluations with real student
questions exist (Henkel et al., 2024; Yu et al., 2025) and define
the standard a follow-up course-material study would need to
meet. Within those bounds, the aim is simple: when a lightweight
retriever can already find the relevant passage, does a small
generative model add enough value to justify its cost on an
ordinary laptop? [Result placeholder: one-sentence answer once
experiments are complete.]

---

## Adaptation checklist (delete before submission)

- Fill every [result placeholder] from measured results only;
  delete any sentence whose experiment was not run.
- Contributions paragraph: keep only contributions whose table
  or figure exists in the final paper.
- If course-material evaluation is added, widen Paragraph 5
  bounds to match it; if not, keep bounds exactly as written.
- Lewis et al. (2020) and Rajpurkar et al. (2016) are not cited
  here because they are outside the 2021–2026 verified list and
  the exception decision is still pending; add only with explicit
  approval.
- AI-use disclosure statement to be added per target journal
  policy, outside the Introduction.
