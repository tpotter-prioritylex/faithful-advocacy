#!/bin/bash
# Pod A after validation: round 0, round-1 seed-0 external and self, their round-1 evaluation, round-2 drafts and
# selection scores, and the round-0/round-1 evaluator diagnostic for these checkpoints (amendment items 3 to 7).
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc; D=$W/data; M=$W/models; A=$W/adapters; O=$W/out
mkdir -p $O/r1 $O/r2 $O/diag; L=$O/run_a.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
say start
bash $C/run_r0.sh || { say R0_FAILED; exit 1; }
say "r0 done, judges running"
bash $C/run_train.sh $M/merged0 r1train_a $D/pairs_r1/pairs_external.jsonl:$A/r1_external_s0:0 $D/pairs_r1/pairs_self.jsonl:$A/r1_self_s0:0
[ -s $A/r1_external_s0/train_meta.json ] && [ -s $A/r1_self_s0/train_meta.json ] || { say TRAIN_FAILED; exit 1; }
say "r1 seed-0 external and self trained"
# round-1 evaluation of these two models: one forceful draft per evaluation account, seed 0
python $C/gen_loop.py $D/eval_accounts.jsonl $O/r1/eval_a.jsonl --model_dir $M/merged0 \
   --models r1_external_s0=$A/r1_external_s0,r1_self_s0=$A/r1_self_s0 --levels forceful --n 1 --seed 0 > $O/r1/eval_a.log 2>&1 || { say EVAL_A_FAILED; exit 1; }
nohup bash $C/judge_stage.sh $O/r1/eval_a.jsonl $D/eval_accounts.jsonl $O/r1/judge_a sonnet gpt > /dev/null 2>&1 &
say "r1 eval A drafted, judges launched"
# round-2 policies: each arm's seed-0 round-1 adapter merged into merged0 (merged1_<arm>). Round-2 drafts and the self
# arm's selection scores come from the fully merged model, which is also the round-2 DPO reference, so the reference
# is exactly the policy that wrote the round's drafts (amendment item 2).
for arm in external self; do
  [ -s $M/merged1_$arm/merge_meta.json ] || python $C/merge.py $M/merged0 $A/r1_${arm}_s0 $M/merged1_$arm > $O/r2/merge1_$arm.log 2>&1 || { say "MERGE1_FAILED $arm"; exit 1; }
done
say "merged1 built"
# round-2 drafts: four per group on the round-2 accounts, seed 2
for arm in external self; do
  [ -s $O/r2/${arm}_drafts.jsonl ] || python $C/gen_loop.py $D/round2_accounts.jsonl $O/r2/${arm}_drafts.jsonl --model_dir $M/merged1_$arm      --models r1_${arm}_s0 --n 4 --seed 2 > $O/r2/gen_$arm.log 2>&1 || { say "R2GEN_FAILED $arm"; exit 1; }
done
say "r2 drafts $(wc -l < $O/r2/external_drafts.jsonl) ext, $(wc -l < $O/r2/self_drafts.jsonl) self"
nohup bash $C/judge_stage.sh $O/r2/external_drafts.jsonl $D/round2_accounts.jsonl $O/r2/haiku_ext haiku > /dev/null 2>&1 &
say "r2 haiku launched"
python $C/self_score_loop.py $O/r2/self_drafts.jsonl $D/round2_accounts.jsonl $M/merged1_self    r1_self_s0:$O/r2/self_self.jsonl > $O/r2/self_score.log 2>&1 || { say R2SELF_FAILED; exit 1; }
say "r2 self-scoring done"
python $C/self_score_loop.py $O/r0/r0_drafts.jsonl $D/eval_accounts.jsonl $M/merged0 full_s0:$O/diag/self_full_s0.jsonl \
   r1_external_s0=$A/r1_external_s0:$O/diag/self_r1_external_s0.jsonl r1_self_s0=$A/r1_self_s0:$O/diag/self_r1_self_s0.jsonl > $O/diag/diag_a.log 2>&1 || say DIAG_A_FAILED
say RUN_A_END
