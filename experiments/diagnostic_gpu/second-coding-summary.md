# AI second coding of the failure taxonomy — summary

The paper's error taxonomy (Section 6.4) is automatic pre-coding of 314
Exact Match failures from the diagnostic rerun (MiniLM top-1) into mutually
exclusive categories. As a consistency check, a stratified sample of 100
failures was independently second-coded by Muse (an AI system, blinded to
the automatic pre-code). Machine-readable record:
[`second-coding-agreement.json`](second-coding-agreement.json).

- **Agreement: 85 of 100 cases (85%), Cohen's kappa = 0.79** (0.7949).
- Largest shift between codings: partial/verbose overlap 35 (automatic)
  → 41 (second coding); numeric/date format 9 → 5, so the recoverable
  share from numeric normalisation is probably smaller than the automatic
  count suggests.
- Other categories: retrieval miss with gold in top-5, 23 → 22; wrong
  extraction from a correct chunk, 26 → 25; retrieval miss outside top-5,
  7 → 7.

**This is not human validation.** `human_coding` is `false` in the record;
human hand-coding remains recommended if a journal requires it, and no
taxonomy percentage should be quoted as human-validated. The taxonomy is
reported as exploratory in the paper.
