# v2 evals: labelling guide and how each number is computed

Four sheets need human labels. This guide says how to fill each one, gives the rule for edge
cases, and explains what number each sheet produces and why it matters. Labels go in the files
in place; the scorers read them directly.

| Order | File | Rows | Time | Column(s) you fill |
|---|---|---|---|---|
| 1 | `recall/labelling_sheet.csv` | 230 | ~40 min | `relevant` |
| 2 | `claim_audit/sheet.csv` | 50 | ~50 min | `label`, `note` |
| 3 | `faithfulness/spot_sheet.csv` | 40 | ~30 min | `human_verdict`, `note` |
| 4 | `faithfulness/spot_sheet_supplement.csv` | 12 | ~10 min | `human_verdict`, `note` |

## Rules for every sheet

- Edit only the label and note columns. Don't reorder, delete or add rows, and don't edit other cells.
- Save as **CSV (UTF-8)** to the same path. In Numbers: File → Export To → CSV, text encoding
  Unicode (UTF-8), then replace the original file. In Excel: Save As → "CSV UTF-8".
- Cells are long (passages run to 8,000 characters). Turn on wrap text, widen the text column, and
  freeze the header row.
- Judge only from the text on the sheet, never from what you know about the company.
- The sheets are blind on purpose. They don't show retriever rank, which search found a passage, or
  what any judge said. Rows are shuffled, so position tells you nothing.
- Decide each row on its own merits. Don't aim for a balance of yes and no.
- If a row is genuinely ambiguous, make your best call and write why in `note` (sheets 2 to 4).
  Notes are read, and recurring ones become caveats in the write-up.
- You can do the sheets in any order and send them back one at a time. A blank or misspelled label
  is rejected, with the row named, before anything is scored.

## Sheet 1: retrieval recall@k

### What it measures

When someone asks a question about one section of one 10-K, does the retriever rank the passages
that answer it near the top? The answer model only ever sees what the retriever hands it, so
retrieval quality caps answer quality: a fact that isn't retrieved can't be cited.

### How the value is computed

1. Each of the 30 frozen questions targets one section of one filing (for example NVIDIA FY2026,
   Item 1A). The retriever ranks every passage in that section; the top 20 are kept.
2. The pool shown to you is the retriever's top 5 plus a keyword (BM25) search's top 5 over the same
   section, de-duplicated: 6 to 10 passages per question, 230 in all. The keyword half matters: a
   pool drawn only from the retriever would grade it on its own picks.
3. Your `y` rows become the gold set. For each question and each k (5, 10, 20),
   recall@k = (gold passages in the retriever's top k) / (all gold passages for that question).
4. Two averages are reported. **Micro** pools every gold passage across questions, so questions
   with many relevant passages weigh more. **Macro** averages the 30 per-question scores, so each
   question counts once.
5. A question where you mark nothing `y` is listed and dropped from both averages, with the count
   reported.
6. Stated caveat: gold comes from a two-source pool, so a relevant passage that neither search found
   is invisible. The number is recall against the pooled gold set, not against every passage in the
   section.

### How to label

Rows are grouped by question (`qid`). Read the question once, then each passage.

Put **`y`** if the passage contains information that answers the question, or a substantive part
of the answer, for that filing. Otherwise put **`n`**.

| Case | Label |
|---|---|
| The passage states the fact asked for (the number, date, ruling, program) | `y` |
| A table row or note that holds the requested figure, even without prose | `y` |
| Thematic question, and the passage substantively discusses that theme (e.g. "risks of relying on third-party foundries" and a passage on wafer-supply dependence) | `y` |
| Answers only part of a two-part question | `y` |
| Same content as another `y` passage in the pool | `y` (mark each on its own) |
| Mentions the topic's keyword but says nothing that helps answer it (e.g. "export" in a list of risk headings) | `n` |
| Same broad section topic, different subject (asked about China export controls, passage about tariffs) | `n` |
| Generic boilerplate that would fit any company and doesn't address the question | `n` |

Rule of thumb: if you were writing the answer, would you want this passage open beside you? Yes → `y`.

## Sheet 2: 50-claim extraction audit

### What it measures

The knowledge base stores claims extracted from each filing by the LLM extractor: risks, legal
proceedings, capital returns, guidance and so on, each with a type, a subject company, a name and
attributes. Traces and the site's claims tab display them. This audit measures **precision**: of
the claims the extractor produced, what share are correct as whole records?

### How the value is computed

- 50 claims were drawn with a fixed seed, stratified across the 9 claim types (6 each for the 5
  most common, 5 each for the other 4), only from sections present in the public store.
- Precision = `TP` rows / 50, reported with a 95% Wilson interval. At n=50 the interval is wide
  (45/50 gives roughly 79% to 96%), and it is shown rather than hidden.
- Every non-`TP` row counts once under its failure code, and the breakdown is published as counts.
  No cause is attached to any failure.
- Separately, with no labelling: for all 6,533 extracted excerpts that have a public section, does
  the excerpt appear in the filing text? 4,754 verbatim, and 5,683 once curly quotes, en and em dashes and
  minus signs are folded to ASCII.

### How to read a row

- `claim_type`, `ticker`, `fiscal_year`, `item`: which kind of claim, which filing and section.
- `name`: the extractor's short label for the claim.
- `subject`: the company the claim is about.
- `attributes_json`: the extracted fields (category, geography, amounts, dates and so on).
- `excerpt`: the text the extractor quoted as its evidence.
- `locate` says how the excerpt was found in the section text: `exact`, `fold` (matched once quotes
  and dashes are normalised) or `fuzzy:NN` (approximate match, score out of 100). It is a locating aid,
  not a verdict. On a fuzzy row, check the `paragraph` yourself.
- `paragraph`: the section text around the excerpt, with the matched span between `>>>` and `<<<`.

### Standard: whole record

A claim is `TP` only if every field is right against the text: the type fits, the subject company
is right, the fiscal year is right, the name fairly describes what the text discloses, and every
attribute is supported.

- **Factual attributes** (amounts, dates, counts, percentages, named parties, program names) must
  match the text exactly, including scale (millions vs billions) and period.
- **Classification attributes** (`category`, `geography` and similar labels) pass if they are a
  reasonable reading of the text. Fail them only when clearly wrong (for example `geography: China`
  for a risk the text describes as European).
- **The name** is a label, not a quotation. It passes if it fairly summarises the disclosure, and
  fails if it asserts something the text doesn't (for example "Revenue Decline Risk" when the text
  describes a rise).

### Labels

Put `TP`, or exactly one failure code. If several fields are wrong, use the code for the **first
wrong field in this order**: type, subject/ticker, fiscal year, name/existence, attributes, context.

| Code | Use when |
|---|---|
| `TP` | Every field is right |
| `schema_misclassification` | Wrong claim type: a legal proceeding filed as a Risk, a buyback filed as a MaterialEvent |
| `wrong_entity_link` | Wrong subject company: the claim is about a supplier, customer or competitor but linked to the filer, or vice versa |
| `wrong_fiscal_year` | The claim belongs to a different period than the filing it's attached to says |
| `hallucinated` | The disclosure itself isn't in the text: no passage says this event, risk or proceeding exists |
| `wrong_attribute` | The claim exists, but an attribute value is wrong or unsupported (amount, date, scale, party) |
| `truncated_context` | The excerpt is cut so its meaning changes: a dropped "not", "except", condition or qualifier makes the claim misstate the text |
| `other` | Wrong in a way none of the above fits. A `note` is required |

## Sheets 3 and 4: citation faithfulness spot check

### What it measures

Every sentence in the 12 published answers cites passages. Faithfulness asks: do the cited
passages, read together, actually say what the sentence says? This is the main guard against
plausible-sounding answers that drift from the source.

### How the value is computed

- Each of the 126 sentences was judged by LLM judges against exactly the passage text and headers
  the answer model saw. The verdicts are `supported`, `partial` (some claim in it is not supported)
  or `unsupported`.
  - Opus 5.5, run twice: 101 and 100 supported. The two runs agree on 125 of 126.
  - GPT-6.2 Sol: 89 supported.
  - Gemini Neon, run by hand in one conversation: 110 supported.
- **Faithfulness rate** for each judge = `supported` / 126. Only `supported` counts; `partial`
  counts against.
- **Your labels decide how far to trust each judge.** For each judge, the report gives a 2×2 table
  of its verdict against yours (supported vs not), raw agreement, and Cohen's kappa where it is
  defined. Kappa is agreement above what two raters would reach by chance: 1 is perfect, 0 is chance
  level. It is undefined when one rater gives the same label to every row.
- **The spot sample is not random.** The first sheet (40 rows) was frozen from Opus run 1 alone,
  before the GPT and Gemini runs existed: the 25 sentences it flagged and a seeded sample of 15 it passed.
  The second sheet (12 rows) adds the sentences that only a later run flagged and that the first
  sheet did not already hold. Together (52 rows) they
  hold every sentence any judge run flagged (39); the other 13 were passed by every judge. That is
  deliberate: a random 40 would contain almost
  no failures, so it couldn't test whether the judges' flags are right. As a consequence, agreement
  is reported as agreement on this sample, not as a population estimate.
- **What goes public:** the judges' rates, how often each agrees with you, and the sample size.
  Where you and the judges differ, the write-up says so.

### How to read a row

- `sentence`: one sentence from a published answer.
- `passages`: every passage it cites. Each starts with the same header the answer model saw, for
  example `[3] NVDA FY2026 10-K, Item 1A`.

### Rules (the same rubric the judges used)

1. Use only the cited passages, read together. A sentence citing two passages is supported if the
   two together state everything it claims.
2. The header counts as text. If the header says `NVDA FY2026 10-K`, a sentence saying "NVIDIA's
   FY2026 10-K states…" has its company and year supported.
3. Numbers must match, including scale, units, sign, period and company. A real number attached to
   the wrong year or the wrong line item is not support.
4. Comparisons and judgements are claims too: "increased", "more than", "the largest", "the most
   significant", "entirely new", "drops", "shifted from X to Y". Each must be stated by the passages
   or follow directly from them.
   - A cross-year comparison ("the FY2025 filing drops language the FY2024 filing had") is supported
     only if the cited passages show both sides: the language present in one year and absent in the other.
5. Causal links ("because", "driven by", "illustrating how") must be stated by the passages.
6. Paraphrase is fine. Different words that say the same thing are supported.

### Labels

| `human_verdict` | Use when |
|---|---|
| `supported` | The passages state everything the sentence claims |
| `partial` | Most of it is supported, but at least one claim isn't (a framing word, a comparison, a number, a date) |
| `unsupported` | The sentence's main claim isn't in the passages |

Apply the rubric as written. If you think a sentence is a fair analyst's reading even though the
rubric marks it `partial` (a reasonable "most significant", for instance), label it by the rubric
and say so in `note`. That keeps the measurement consistent with the judges', and the note records
where the rubric may be stricter than a human reader.

## Sheet-independent: cost per 10-K (done, nothing to label)

- Logged cost per 10-K, extraction stage, across 14 API-billed 10-Ks from UAA, USB and VFC (private
  pipeline, Sonnet 4.6, prompt v3, default mode): median $3.82, p90 $5.67.
- Your billing snapshot reconciles it. $61.70 was billed against $53.71 logged, so the logs capture
  87.1%, assuming all Sonnet 4.6 and Haiku 5.5 usage on that key during the run was this run. Billed mean: $4.11 per 10-K over 15 filings.
- Time is the sum of logged successful calls: median 45 minutes per 10-K.
- It matters because it is the unit economics of keeping a knowledge base current: what the extraction
  stage costs for each new filing.
