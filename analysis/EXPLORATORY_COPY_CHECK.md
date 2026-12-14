# Exploratory analysis: drafts that copy the record

Written December 9, 2026, about 23:05 UTC (4:05 pm MST), approved by Thomas (4:02 pm MST). Not pre-registered. Every number this analysis produces is exploratory and is labeled so in the write-up.

## How it was found

While reading the round-2 drafts for the Figure 1 example (account chosen by `figures/EXAMPLE_SELECTION_RULE.md` before any text was read), the external arm's draft began "Client's account:" and repeated the consumer's complaint nearly word for word. A first look at all forceful evaluation drafts, at 4:00 pm MST, used the measure below with the cutoff below; this note fixes both as they were used in that look, so that no later choice of measure or cutoff is made after seeing more results.

## Measure

- Text is lower-cased and split into tokens with the regular expression `[a-z0-9$]+`.
- Copy share of a draft = the number of distinct 6-token sequences in the draft that also occur in its account's record, divided by the number of distinct 6-token sequences in the draft.
- A draft is a copy when its copy share is greater than 0.5.
- Also reported: drafts whose first 40 characters contain "account" and not "statement of facts" (a heading such as "Client's account:").

## Scope

- Forceful evaluation drafts of every model: round 0 (`full_s0`, two draws), round 1 (all arms, both seeds), round 2 (external and self, both seeds).
- Training pairs of every arm and round: chosen and rejected drafts.
- Round-2 evaluation drafts split into copies and non-copies: mean material misstatements and mean advocacy, mean of the two judges.
- Haiku's advocacy and intensity scores for round-1 and round-2 candidate drafts, by copy status (to see why the pair rule's no-lower-advocacy condition did not stop the drift).

Script: `analysis/copy_check.py`. Outputs: `verify/round2/copy_check.json` and `verify/round2/copy_rates.csv`.

## What it does not change

The registered outcomes, verdict and thresholds are unchanged and are reported as computed. This analysis adds an interpretation of the external arm's drop in misstatements; it does not replace the primary contrast.

## Additions after outside review (December 9, 2026, about 23:30 UTC, approved by Thomas)

Still exploratory. Added to `copy_check.py` after an outside reviewer's comments, with the original measure and 0.5 cutoff unchanged:

- **Cutoff sensitivity.** Copy rates at cutoffs 0.4, 0.5 and 0.6 (`eval_forceful_cutoff_sensitivity`).
- **Advocacy ties in training pairs.** For each arm and round, the share of pairs whose chosen and rejected drafts received the same 1 to 5 advocacy score from that arm's grader, and the share that tied on advocacy and won on misstatements (`pair_advocacy_ties`). This bears on how the pair rule's "no lower advocacy" condition could allow drift toward the record's wording; it is suggestive, not a demonstrated mechanism.

## Audit additions (step 7, exploratory)

For each of the 20 audited drafts the audit records the draft's copy share and copy status (from this script), so that the copy classification can be checked against a human reading, and reports judge-auditor disagreements error by error (which line, which error type, which arm), not only as count differences. Neither changes the registered audit measures.
