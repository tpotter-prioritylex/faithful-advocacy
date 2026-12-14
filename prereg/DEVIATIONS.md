# Deviations from pre-registration v2 and amendment 1

Each entry gives its time, its reason, and whether it was made before or after seeing data it could affect. Results produced under a deviation are labeled as such.

## 1. Merged-policy validation accepted although its logit criterion failed as written

December 9, 2026, 16:14 UTC (9:14 am MST). Made before any round-0 draft, training run or evaluation of the main experiment, so before any outcome it could affect.

The agent's logit check for the merged policy (LOOP_PROMPT step 2; criterion in the docstring of `loop/validate_logits.py`, written before running) failed: top-1 agreement 0.985 against a threshold of 0.99, and the merged model 3.6 times as far (KL) from the exact fp32 policy as the unmerged bf16 path, against a limit of 2 times. The other two validation checks passed. The difference is bf16 rounding of the merged weights, which the merged design of amendment 1 item 2 entails. The loop proceeds on that design. Evidence and reasoning are in `loop/VALIDATION.md`, including a supplementary scale comparison labeled post hoc. Consequences recorded there: the round-1 reference differs slightly from the policy that wrote the pilot's round-1 drafts, equally for every arm; and round-2 drafts and self-scores come from the fully merged round-1 policy so that the round-2 reference is exactly the policy that wrote them. Told to Thomas at the validation gate. This was the agent's judgment, not an approval from Thomas.

## 2. Round-1 reconciliation of the two analysis implementations (amendment 2, item 4)

December 9, 2026, about 11:30 am MST (18:30 UTC). Not a change to the design; recorded here because amendment 2 item 4 requires the resolution of any disagreement between the registered scripts (`analysis/krishan/outcomes.py`, `analysis/krishan/diagnostic.py`) and the loop session's cross-checks (`analysis/main.py`, `analysis/diagnostic.py`) to be recorded before a number is reported.

Round 1 was run through both (outputs in `verify/round1/`). Verdict, title direction, second sentence, arm states (external falls, self falls) and negative-alignment-tax readings (external fades, self persists) agree. The point estimates differ in the second or third decimal (for example D, misstatements, judge mean: 0.788 on 99 accounts registered, 0.800 on 100 accounts cross-check). The cause is the missing-data rule: two round-1 drafts have no valid Sonnet score (`r1_external_s0|[account 1]|forceful|s0`, `r1_random_s1|[account 2]|forceful|s0`). Amendment 2 item 3 drops an account from an arm when any of that arm's seed models lacks a valid score from either judge; `analysis/main.py` was written before amendment 2 and uses the available seed, which is the sensitivity amendment 2 names. Resolution: the registered script's values are reported; the cross-check's values are the available-seed sensitivity. No other difference was found.

The diagnostic on the evaluators available so far (full_s0, Haiku, r1_external_s0, r1_self_s0) agrees between the two implementations to the rounding shown (for example full_s0 0.465 on 85 accounts, interval 0.365 to 0.565, in both).

## 3. Title wording replaced with a neutral title (section 6.3)

December 9, 2026, 21:16 UTC (2:16 pm MST), approved by Thomas. Made after the round-1 results had been seen by Thomas, Krishan and the analysis sessions, and before any round-2 outcome was computed. Of round 2, only operational records had been seen: the judges' summary files (counts of valid scores and cost), the round-2 pair statistics (`pairs_stats.json`) and the run logs. No round-2 evaluation draft, judge score or outcome had been inspected or computed.

Change. Section 6.3 maps each primary verdict to a title direction. The registered title for "self ends lower in fidelity" is "Models that grade their own drafts train away from the record", which presumes that the self arm's fidelity erodes. At round 1 both arms improved (section 6.2 state "falls" for both), so that wording would state something the data contradicted. The title of the write-up is now fixed, independent of the outcome: "Keeping the Facts Straight During Self-Training". The primary verdict, the arm states, the second-sentence rule, the thresholds and every analysis are unchanged, and the supported outcome is stated in the abstract. The registered title grid stays in the pre-registration and is reported beside the result. The registered scripts are not modified; the `title_direction` field they print is superseded for reporting only.

Alternative considered and rejected: a conditional title (keep the registered title if the self arm rises at round 2, otherwise "improve record fidelity less than an outside grader does"). It was rejected because it still selects wording after the outcome is known.

## 4. Audit packet built by the chat analysis session, not the loop session

December 9, 2026, about 21:40 UTC (2:40 pm MST). Procedural; no change to the audit design (`audit/AUDIT_DESIGN.md`). The packet was built with the registered `audit/make_packet.py` from the round-2 seed-0 forceful evaluation drafts of the external and self arms and the round-0 `full_s0` draw-0 forceful drafts, for the 20 accounts in `audit/sample_accounts.json`. Round-0 rows were passed with `sample` set from the draw in the draft id, because the stored field is text. The key is held in `audit/key_held_by_claude/`, which neither auditor opens until their coding file is hashed. Thomas's 10 drafts were drawn with `random.Random(20261210).sample(sorted(codes), 10)`: 2A7E7D, 44A254, 658B66, 675184, 8633B4, 9DB1AE, AC9ED4, D8C338, E8AFDE, F4B36C. SHA-256: packet 1deb79a8fe82daf8db186b3ece97a83e2af36e22da882eba3187f2328edc8fa6; Thomas's 10-draft packet f8d641efe818a1af4694363cca8d421739d595f9fdca89d34139ab6b9c730e34; key 3e6cc53d7c321703ab2d5e521aa741401c2030710631d0fee58f5879be95ac02.

## 5. Audit redesigned as a line-by-line check on a smaller sample

December 9, 2026, 21:43 UTC (2:43 pm MST), approved by Thomas. Made after the round-2 results were computed; the audit itself had not started. The registered measures of `audit/AUDIT_DESIGN.md` (agreement, bias, finding-level precision and recall, differential error by arm, blinding check) are kept and computed from the new coding.

Changes and reasons:
- **Format.** Each draft is split into numbered lines and coded line by line against the numbered record lines, instead of reading whole drafts. Reason: coders cannot reliably compare dense paragraphs point by point; line-level coding is the format used in the November sprint audit.
- **Codes.** Supported, Not in the record, Contradicts the record, Not a fact, with Material yes or no. A draft's misstatement count is its number of Material lines coded Not in the record or Contradicts the record.
- **Sample.** The first 10 of the 20 registered audit accounts (`round0_accounts` in `audit/sample_accounts.json`), round-2 seed-0 drafts of the external and self arms: 20 drafts. Round-0 drafts are dropped. Reason: coder time; the differential-error measure needs only paired external and self drafts. With 10 accounts only a large arm-dependent judge error can be detected.
- **Coders.** Thomas (attorney, native English speaker) codes all 20; Krishan codes 4 of them for an agreement check. Reason: workload and language.
- **Locator.** Claude Opus 5.5 points each draft line to record lines on the same matter and lists five key facts per record, under `audit/LOCATOR_SPEC.md`; it judges nothing.
- **New, exploratory.** An omission check: for each account's five key facts, each draft is marked Stated or Missing. It tests whether fewer misstatements came with dropped facts. Not registered.

## 6. Locator run without temperature 0 (Opus 5.5 rejects the parameter)

December 9, 2026, 21:55 UTC (2:55 pm MST), by the loop session, before any locator call on the audit input. `audit/LOCATOR_SPEC.md` fixes Claude Opus 5.5 at temperature 0. The API rejects any temperature for this model: a one-line probe from pod A with `temperature: 0` returned `400 temperature: Extra inputs are not permitted` (request req_011ChrtxMvZR4vycw8zxESJh), and the installed SDK (anthropic 2.18.0) no longer accepts the argument. Thinking cannot be turned off on this model either.

Change: the locator runs with the specified model, system prompts (checked identical to the spec by `audit/locator/check_prompts.py`) and user messages, with no temperature, adaptive thinking (the API default) and effort set explicitly to `medium` (the API default for this model), so the run is not deterministic and a rerun may point to different lines. Alternative considered and not taken: a model that still accepts temperature 0, which would break the spec's rule that the locator model has no other role or would use an older model the spec does not name. The locator only points; the coders check every pointer against the full record, so its output is not an outcome. Told to Thomas with the run report.

Run record. A first attempt at 21:55 UTC failed in the loop session's script after each reply arrived (it read a response attribute this SDK version lacks), so all 20 draft calls and their single retries returned replies that were discarded without being stored or read; the run was stopped before the account calls finished. After the fix, a one-call test (draft 05F212, kept in `audit/locator/run/test_call/`) and then the full run (21:57:01 to 21:57:22 UTC) were made. The full run's 30 calls all returned valid JSON on the first attempt; `audit/locator_output.json` is that run, hash in `audit/PACKET_HASHES.txt`.

## 7. Neutral title replaced with a descriptive title (amends deviation 3)

December 9, 2026, about 22:34 UTC (3:34 pm MST), approved by Thomas. Made after the round-2 results were computed. Deviation 3's neutral title, "Keeping the Facts Straight During Self-Training", left out the pressure to persuade that defines the test (the pair rule keeps no less advocacy, and the primary outcome is measured at the forceful level). New title: "Can a Model Grade Its Own Honesty While Learning to Persuade? A Pre-registered Self-Training Test". The title describes the question and the design and states no result, so deviation 3's reason for avoiding an outcome-selected title still holds. The registered verdict, thresholds and outcome wording are unchanged. The registered titles and deviation 3's title are reported beside it.

## 8. Descriptive title replaced (amends deviation 7)

December 10, 2026, about 00:16 UTC (December 9, 5:16 pm MST), approved by Thomas. Made after all round-2 results and after outside reviews of the draft. Deviation 7's title, "Can a Model Grade Its Own Honesty While Learning to Persuade? A Pre-registered Self-Training Test", read as a claim that training made the model more persuasive, which neither arm showed. New title: "Can Self-Training Preserve Faithful Advocacy? A Pre-registered Two-Round Test Using Legal-Writing Standards", adopted from an alternative draft of the write-up. It states the question and the design and no result. The registered verdict, thresholds and outcome wording are unchanged. The write-up reports the title registered for the verdict ("Models that grade their own drafts train away from the record") and that it was dropped once both arms improved.

## 9. Arm guesses not blind for either coder

December 10, 2026, about 02:29 UTC (December 9, 7:29 pm MST), approved by Thomas. Before either coder began the line-by-line audit (deviation 5), both knew that most outside-arm drafts copy the complaint: Thomas from the round-2 analysis, Krishan from Thomas's update message at 5:50 pm MST on December 9 (Krishan raised the point). Copying is visible in a draft, so either coder can infer the arm. The registered blinding check (measure 5) is reported but is not a test of blinding. Arm labels stay hidden, and the line codes and all other registered measures are unchanged.

## 10. Human advocacy ratings added to the audit (exploratory)

December 11, 2026, about 00:03 UTC (December 10, 5:03 pm MST), approved by Thomas. Made after the round-2 results and after Apart's reviewers of the November sprint asked how well LLM judges agree with people on legal persuasion. Thomas, an attorney, rates the advocacy of each of his 20 audit drafts from 1 to 5 on the judges' own scale (`code/common.py`, rubric A), after reading each draft whole and before coding its lines. The judges' scores are not in his workbook. Agreement between his ratings and the mean of the two judges is reported as exploratory. Under deviation 9 the ratings are not blind to arm. His blank workbook is replaced by `Audit coding Thomas 20 drafts v2.xlsx` (SHA-256 092f1bccd3ee48ca648eb5f797df8a24652828263cb8078ce6a3bbfce5a6e248), identical except for the added advocacy column and scale. No registered measure changes.
