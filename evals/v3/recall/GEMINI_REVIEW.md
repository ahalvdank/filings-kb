# Gemini review of the v3 recall candidates (pasted by Andrew, 2026-12-01 20:46)

This is the provenance record for `evals/v3/recall/questions.yaml` (frozen at 132e143). It will be committed as `evals/v3/recall/GEMINI_REVIEW.md` once the pool build finishes.

- **PART 1:** Gemini's 30 questions, saved as `questions_gemini.yaml`. Gemini reports:
  - 0 `check_disjoint` collisions against v2 (max Jaccard 0.33) and 0 against Claude's set (max 0.30);
  - 0 v2 scope overlap;
  - all 11 companies covered;
  - 15 fact / 15 thematic;
  - 20 of 30 in table-heavy sections.
- **PART 2:** Gemini's critique of Claude's 30. It names four set-level issues:
  - 11 compound questions;
  - conceptual repeats of v2 (v3c10, v3c12, v3c17);
  - six omnibus litigation questions;
  - a prior-FY skew of 28 of 30.

  It rated 10 Claude questions Keep, 8 Maybe and 12 Drop.
- **Final selection:** Gemini's "Keep (30)" ranking, 20 Gemini plus 10 Claude questions:

  v3c01 c03 c06 c08 c09 c16 c20 c21 c23 c27; v3g02 g03 g04 g05 g07 g10 g12 g13 g14 g15 g17 g18 g19 g20 g23 g25 g26 g27 g29 g30

  v3c20 was trimmed to "How did Reality Labs perform in 2023?", as both Gemini and Andrew suggested.

**Method caveat for the write-up:** the final 30 match the ranking of one of the two question authors exactly, and that author ranked its own questions as two-thirds of the Keep tier. Andrew adopted the ranking. The selection is therefore not an independent third-party pick, as v2's was. This is a statement of method, not a claim about bias.

## Revision: 40 questions (Andrew, 2026-12-01 21:02)

Andrew chose to balance authorship: the best 20 of each author, 40 in total.
- **Gemini, 20:** its own Keep 20.
- **Claude, 20:**
  - the 10 that Gemini rated Keep;
  - Gemini's 8 "Maybe" questions: c02, c05, c11, c15, c19, c22, c28, c29. Of these, c05, c11, c28 and c29 were trimmed to a single question, as Gemini suggested;
  - 2 Drop-tier questions rewritten to fix the flaw Gemini named: c07 now asks about the KC-46A loss only, and c14 about the VLSI dispute only. Gemini did not review the rewrites.

With equal authorship, the single-author selection caveat above no longer applies. The remaining caveat is that the two rewrites are unreviewed.
