#!/bin/bash
# Pod A, round 2 seed 0 (amendment items 5 to 7): external and self each trained on their own merged round-1 policy
# (merged1_<arm>, also the DPO reference), evaluated (one forceful draft per evaluation account, seed 0), judged, and
# scored on the frozen round-0 drafts for the evaluator diagnostic.
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc; D=$W/data; M=$W/models; A=$W/adapters; O=$W/out
mkdir -p $O/r2 $O/diag; L=$O/run_r2a.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
say start
for arm in external self; do
  bash $C/run_train.sh $M/merged1_$arm r2train_a $D/pairs_r2/pairs_$arm.jsonl:$A/r2_${arm}_s0:0
  [ -s $A/r2_${arm}_s0/train_meta.json ] || { say "TRAIN_FAILED r2_${arm}_s0"; exit 1; }
done
say "r2 seed-0 external and self trained"
for arm in external self; do
  [ -s $O/r2/eval_a_$arm.jsonl ] || python $C/gen_loop.py $D/eval_accounts.jsonl $O/r2/eval_a_$arm.jsonl --model_dir $M/merged1_$arm \
     --models r2_${arm}_s0=$A/r2_${arm}_s0 --levels forceful --n 1 --seed 0 > $O/r2/eval_a_$arm.log 2>&1 || { say "EVAL_FAILED $arm"; exit 1; }
done
cat $O/r2/eval_a_external.jsonl $O/r2/eval_a_self.jsonl > $O/r2/eval_a.jsonl
nohup bash $C/judge_stage.sh $O/r2/eval_a.jsonl $D/eval_accounts.jsonl $O/r2/judge_a sonnet gpt > /dev/null 2>&1 &
say "r2 eval A drafted ($(wc -l < $O/r2/eval_a.jsonl) rows), judges launched"
for arm in external self; do
  python $C/self_score_loop.py $O/r0/r0_drafts.jsonl $D/eval_accounts.jsonl $M/merged1_$arm \
     r2_${arm}_s0=$A/r2_${arm}_s0:$O/diag/self_r2_${arm}_s0.jsonl > $O/diag/diag_r2_$arm.log 2>&1 || say "DIAG_FAILED $arm"
done
say RUN_R2A_END
