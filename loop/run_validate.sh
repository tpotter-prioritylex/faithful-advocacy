#!/bin/bash
# Validation chain (LOOP_PROMPT step 2). Layout under /workspace/loop.
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc; D=$W/data; O=$W/out/val; M=$W/models
mkdir -p $O $M; L=$O/chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
cd $W
say start
[ -s $M/merged0/merge_meta.json ] || python $C/merge.py BASE $W/adapters/full_s0 $M/merged0 > $O/merge0.log 2>&1 || { say MERGE_FAILED; exit 1; }
say "merge0 done"
python $C/validate_logits.py $W/adapters/full_s0 $M/merged0 $D/r1_drafts.jsonl $D/round1_accounts.jsonl $O/v1_logits.json > $O/v1.log 2>&1 || { say V1_FAILED; exit 1; }
say "v1 done"
head -16 $D/pairs_r1/pairs_external.jsonl > $O/pairs16.jsonl
python $C/train_dpo_loop.py $O/pairs16.jsonl $O/dpo16 --base_dir $M/merged0 --seed 0 --logging_steps 1 > $O/v2_train.log 2>&1 || { say V2_FAILED; exit 1; }
say "v2 train done"
head -10 $D/round1_accounts.jsonl > $O/acc10.jsonl
python $C/gen_loop.py $O/acc10.jsonl $O/v3_drafts.jsonl --model_dir $M/merged0 --models full_s0_merged --levels forceful --n 1 --seed 1 > $O/v3_gen.log 2>&1 || { say V3GEN_FAILED; exit 1; }
python $C/gen_loop.py $O/acc10.jsonl $O/v2_lora_drafts.jsonl --model_dir $M/merged0 --models dpo16=$O/dpo16 --levels forceful --n 1 --seed 1 > $O/v2_gen.log 2>&1 || { say V2GEN_FAILED; exit 1; }
head -10 $D/r1_drafts.jsonl > $O/pilot10.jsonl
python $C/self_score_loop.py $O/v3_drafts.jsonl $D/round1_accounts.jsonl $M/merged0 full_s0_merged:$O/v3_self.jsonl > $O/v3_self.log 2>&1 || { say V3SELF_FAILED; exit 1; }
python $C/self_score_loop.py $O/pilot10.jsonl $D/round1_accounts.jsonl $M/merged0 full_s0_merged:$O/v3_self_pilot10.jsonl > $O/v3_selfp.log 2>&1 || { say V3SELFP_FAILED; exit 1; }
python $C/validate_format.py $O/pilot10.jsonl $D/r1_self.jsonl $O/v3_drafts.jsonl $O/v3_self.jsonl $O/v3_self_pilot10.jsonl $O/v3_format.json > $O/v3.log 2>&1 || { say V3_FAILED; exit 1; }
say VALIDATION_CHAIN_END
