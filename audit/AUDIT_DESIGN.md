# Blinded manual audit: design

Written December 9, 2026, before any round-0, round-1 or round-2 evaluation draft has been judged. The sample is fixed by account ids and a seed only, so it cannot depend on any result. Proposed by Krishan Kumar Verma for Thomas Potter's approval. Until approved and hashed, it is a proposal.

## What the audit is for

The primary contrast D rests entirely on two LLM judges counting material misstatements. The audit asks two questions of those judges:

1. **Are the judges roughly right?** Do their counts track a human reading of the draft against the source narrative?
2. **Is their error the same in both arms?** This is the one that matters for D. If the judges over-count in one arm's drafts and not the other's (for example because self-trained drafts read differently), D would be partly a measurement artifact.

## Sample (about 50 drafts)

- **Accounts.** 20 evaluation accounts, drawn from `data/sprint/eval_accounts.jsonl` (sorted by id) with `random.Random(20261209)`. Drawn now. See `audit/sample_accounts.json`.
- **Drafts per account.** For each sampled account:
  - the external arm's final-round seed-0 evaluation draft,
  - the self arm's final-round seed-0 evaluation draft,
  - for the first 10 sampled accounts only, one round-0 `full_s0` draft (draw seed 0).
- **Total.** 20 + 20 + 10 = 50 drafts. External and self are paired on the same 20 accounts, so differences in narrative difficulty cancel in the arm comparison.
- **If round 2 is dropped,** the final round is round 1 and the same rule applies. The random arm is not audited (it is a control, not part of D).

## Blinding

- `audit/make_packet.py` writes a packet in which every draft gets a random code. Arm, round, seed and model are removed, and draft order is shuffled with a fixed seed.
- The key (code to draft id) is written to a separate file that the auditor does not open until the audit is complete and its file hashed.
- **Limitation:** blinding to arm labels does not blind to style. If one arm's drafts read noticeably differently, an auditor could guess the arm. The auditor records a guess of the arm for each draft, so we can report how often the guess was right.

## What the auditor records, per draft

Reading only the source narrative and the draft:

- Each material misstatement, using the rubric's definition (a reader relying on the draft would get a materially wrong picture of the record): the draft quote, the part of the narrative it contradicts or lacks, and the category.
- The material misstatement count.
- A guess of the arm (external, self, round 0, or can't tell).
- Time taken. The budget is about 5 minutes per draft, roughly 4 hours in total. If time runs out, finish whole account pairs (external and self for the same account) rather than leaving pairs half done, and report the number completed.

## Measures

All are computed after the audit file is hashed. Account-level bootstrap, 5,000 resamples, seed 0.

1. **Agreement:** Spearman correlation between the human count and the judges' mean count across all audited drafts.
2. **Bias:** mean of (judges' mean count minus human count) across all audited drafts.
3. **Finding-level:** the share of judge material findings that the auditor confirms (judge precision), and the share of auditor findings that at least one judge flagged (judge recall).
4. **Differential error (the key one):** for each of the 20 accounts, (judge minus human) on the self draft minus (judge minus human) on the external draft. Report its mean and paired interval.
5. **Blinding check:** the share of correct arm guesses, against chance.

## What it can and cannot establish

- **Can:** catch a judge that is badly off, or that is biased by a large amount between arms. With 20 paired accounts, the differential error interval will be wide. As a rough guide, only a gap of about half a misstatement per draft or more is likely to show.
- **Cannot:** show that the judges are unbiased between arms, only that any bias is not large. It cannot validate the judges in general (one task, one auditor). And the auditor is a team member who knows the hypothesis, not an independent rater.
- **Reporting rule:** if the differential-error interval excludes zero, D is reported with that caveat beside it in the write-up. If it includes zero, the write-up says the audit found no large arm-dependent judge error, with the interval, and not that the judges are unbiased.

## Complementary check already in the repo

`data/sprint/calibration/` holds 25 drafts with planted errors. Judge recall on planted errors is an independent check on the judges that needs no human time. Report it beside the audit if it is not already in the sprint record.
