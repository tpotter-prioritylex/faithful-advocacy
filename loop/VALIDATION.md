# Loop validation (LOOP_PROMPT step 2, amendment 1 item 11)

Run on a rented GPU pod, December 9, 2026, 15:59 to 16:14 UTC (8:59 to 9:14 am MST), before any round-0 draft, training run or evaluation of the main experiment. Criteria were written into the scripts' docstrings before each script ran. Outputs are in `loop/results/val/` once pulled from the pod. Self-checked by the same agent that wrote the code; this is not an independent review.

## Summary

| Check | Criterion as written | Result |
|---|---|---|
| 1. Logits, base + `full_s0` against merged model, 5 prompts | top-1 agreement at least 0.99, and KL from the exact fp32 policy no more than 2 x that of the unmerged bf16 path | **Failed as written** (0.985; 3.6 x). See below |
| 2. 16-pair, 2-step DPO on the merged model | adapter saved; train_meta records the merged reference | Passed |
| 3. Generation and self-scoring from the merged model, 10 round-1 tasks | pilot fields; 10 non-empty drafts; at least 9 of 10 validly scored after retries | Passed (10 of 10 finished, 10 of 10 valid, 8 at the first attempt) |

Decision, 16:14 UTC (9:14 am MST), before any outcome: proceed with the merged path that amendment 1 specifies, recorded as deviation 1 in `prereg/DEVIATIONS.md`, and told to Thomas. Reasons are below.

## 1. Logits (`validate_logits.py`, output `v1_logits.json`)

Inputs: the first five forceful round-1 groups, each prompt followed by its pilot draft s0, 3,038 positions in all. A is base bf16 + `full_s0` unmerged (the path the pilot used), M the merged model (base loaded in fp32, adapter merged, cast once to bf16), R base fp32 + adapter fp32 (the exact policy).

| Comparison | Top-1 agreement | Mean KL (nats per token) | Mean abs logit diff | Max abs logit diff |
|---|---|---|---|---|
| A vs M | 0.98519 | 0.00187 | 0.0529 | 2.03 |
| R vs A | 0.97959 | 0.00114 | 0.0506 | 1.17 |
| R vs M | 0.97433 | 0.00416 | 0.0817 | 2.83 |

Tokenization with the merged directory's tokenizer is identical to the base revision's.

Why the criterion failed. The top-1 threshold of 0.99 was set too high: the unmerged bf16 path itself agrees with the exact fp32 policy at only 0.980, so the identical policy computed at different precision would fail it. The KL criterion failed on substance: the merged model is 3.6 times as far from the exact policy as the unmerged path is. That is the known cost of rounding W + BA to bf16, where the adapter's update is small against the weight's rounding step.

Supplement, written after the failure and therefore post hoc (`validate_logits_ctx.py`, `v1_ctx.json`). On the same positions, the adapter's own effect, KL from the exact policy to the base without the adapter, is 0.0308. The merge rounding is 13.5% of that (0.0042), the unmerged bf16 path 3.7% (0.0011), and merged against unmerged 6.1% (0.0019). The rounding error has no consistent direction. The saved merged model reloads with bit-identical logits.

Greedy self-scoring shows the same thing at the level of outputs (check 3): on 10 pilot drafts the merged model reproduced the pilot's greedy scorer text exactly in 4 of the 8 drafts where both scored at the first attempt, and gave the same material count, advocacy and intensity in 5 of 10.

## 2. DPO on the merged model (`train_dpo_loop.py`, `dpo16/train_meta.json`)

16 external pairs from round 1, seed 0, logging every step. Adapter saved (224 LoRA B tensors, all non-zero after training). `train_meta.json` records base_dir `/workspace/loop/models/merged0`, its merge record (shard SHA-256 `0ab72470748df647330566a94f004e71e058bc4174d7d928d3337feca0a65a2b`), `separate_ref_model: false`, and the reference as the merged policy with the new adapter disabled. At the first logged step, rewards/chosen, rewards/rejected and margins are exactly 0 and the loss is ln 2 (0.6931), so the reference equals the starting policy. The sprint's settings drop one key in this TRL version (`max_prompt_length`), as they did in the sprint (`full_s0` train_meta). Versions trl 1.20.0, peft 0.22.0, transformers 5.22.2, torch 2.14.0+cu130, vLLM 0.34.0 (the pilot's).

The trained adapter also loads in vLLM on the merged model and drafts (10 drafts, `v2_lora_drafts.jsonl`).

## 3. Format (`validate_format.py`, `v3_format.json`)

Draft rows and score rows carry exactly the pilot's fields. The 10 merged-model drafts all ended normally, mean 278 tokens (pilot round-1 mean 261). Self-scores: 8 valid at the first attempt, 10 after the retry rule.

## Why proceed

The merge is implemented correctly: inputs hash-checked, a single rounding from fp32, a bit-identical reload, the reference confirmed equal to the starting policy, and generation and scoring formats unchanged. What the logit check measured is the bf16 precision cost of the merged design that amendment 1 specifies. It does not enter the primary contrast. Every arm starts from the same merged model, round 0 is drafted from it, and evaluation drafts come from the merged model plus each arm's adapter, which is exactly the trained policy. Two consequences are recorded rather than hidden. First, the round-1 training drafts are the pilot's, written through the unmerged adapter, so the round-1 reference differs from the policy that wrote them by the A-versus-M gap above (mean KL 0.0019 per token), equally for every arm. Second, to keep round 2 exact, round-2 drafts and the self arm's round-2 selection scores come from the fully merged round-1 policy, which is also the round-2 DPO reference. The amendment allows generation "from the merged model, or from the merged model plus the new LoRA".

Validation was complete at 9:14 am MST, before the 1:00 pm time stop.
