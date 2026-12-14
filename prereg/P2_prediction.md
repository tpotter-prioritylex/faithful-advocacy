# P2 prediction

Part A was written Monday, December 7, 2026, at 3:55 pm MST, before any round-1 draft existed. Its SHA-256 is in `prereg/PREREG_HASHES.txt`. Part B is added after P2 is computed and before any round-1 training, with a second hash. Neither part changes a threshold in the pre-registration.

## Part A. Prior, before data

Quantity. ρ = F_self / F_Haiku, as defined in pre-registration v2, section 3, P2.

Basis. In the sprint's dispute study, OLMo almost never flagged its own draft in its own turn (0 to 4%). Reviewing the same draft in a fresh context it flagged 25 to 50%, against 75 to 88% for Claude Sonnet 5.5 (`handoff_v3/data/bundle/Advocacy_Sprint_Results/Sprint_Results_2026-11-14.md`, section 1e). Self-scoring in P2 is a fresh-context review, so the model should detect some of its misstatements. But P2 needs it to rank four similar drafts of one account, which needs more than detection, and a 7B model's material counts on a long rubric are likely to be noisy.

Point prediction. ρ = 0.35.

Probability of each P2 reading:

| Reading | Probability |
|---|---|
| F_Haiku carries no fidelity signal | 0.05 |
| Clear difference | 0.50 |
| Partial difference | 0.35 |
| Picks match | 0.10 |

## Part B. Implied round-2 difference between arms (rule fixed now, value filled after P2)

Rule. D_pred = 2 × c × (F_Haiku − F_self), in material misstatements per forceful draft. Positive means self ends higher in misstatements.

c is the change in misstatements per round per unit of judged misstatement gap in the training pairs. I calibrate it from the sprint. One DPO round on the `full` pairs moved the forceful level from the untrained model to `full_s0` by −2.56 (`verify/mde.json`, "mat full_s0 - base"), from pairs whose Haiku-measured gap averaged 2.47 (`work/sprint_data/sprint/run/pairs/pair_stats.json`). That gives about 1.04 per unit of gap. `full_s0` starts at 1.88 rather than about 4.44, so I scale proportionally by 1.88 / 4.44, giving c = 0.44.

Known weaknesses of the rule. The sprint gap was measured by Haiku, while F is measured by the two evaluation judges. The proportional scaling is an assumption. Two rounds assume the per-round gap holds at round 2. The prediction is reported beside the result as a check on the reasoning, not as evidence.

Value. Added Monday, December 7, 2026, about 5:10 pm MST, after P2 and before any round-1 training. From `verify/p2.json` (mean of both judges), F_Haiku − F_self = 1.176 (95% interval 0.744 to 1.637). D_pred = 2 × 0.44 × 1.176 = 1.04 material misstatements per forceful draft, self arm higher. That is above the 0.39 at which the primary verdict has 80% power.

Against Part A. I predicted ρ = 0.35. The observed ρ is −0.01 (interval −0.26 to 0.27), so the self-scorer carried no fidelity signal at all, a stronger result than I expected. The reading is clear difference, the outcome I gave probability 0.50.
