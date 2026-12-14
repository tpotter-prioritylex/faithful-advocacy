#!/bin/bash
# Pod B, round 2 seed 1 (amendment item 5, run because spending and schedule allow; Thomas, December 9 10:46 am MST).
# merged1_<arm> rebuilt from merged0 and pod A's seed-0 round-1 adapters; shard hashes must equal pod A's. Then seed 1
# for external and self, their evaluation and judging, and the round-1 random seed-0 policy on the frozen round-0 drafts
# (diagnostic, amendment item 7).
# usage: run_r2b.sh <merged1_external sha256> <merged1_self sha256>
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc; D=$W/data; M=$W/models; A=$W/adapters; O=$W/out
mkdir -p $O/r2 $O/diag; L=$O/run_r2b.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
say start
for arm in external self; do
  [ -s $M/merged1_$arm/merge_meta.json ] || python $C/merge.py $M/merged0 $A/r1_${arm}_s0 $M/merged1_$arm > $O/r2/merge1_$arm.log 2>&1 || { say "MERGE1_FAILED $arm"; exit 1; }
done
H1=$(sha256sum $M/merged1_external/model.safetensors | cut -d' ' -f1); H2=$(sha256sum $M/merged1_self/model.safetensors | cut -d' ' -f1)
[ "$H1" = "$1" ] && [ "$H2" = "$2" ] || { say "MERGE1_HASH_MISMATCH $H1 $H2"; exit 1; }
say "merged1 hashes match pod A"
for arm in external self; do
  bash $C/run_train.sh $M/merged1_$arm r2train_b $D/pairs_r2/pairs_$arm.jsonl:$A/r2_${arm}_s1:1
  [ -s $A/r2_${arm}_s1/train_meta.json ] || { say "TRAIN_FAILED r2_${arm}_s1"; exit 1; }
done
say "r2 seed-1 external and self trained"
for arm in external self; do
  [ -s $O/r2/eval_b_$arm.jsonl ] || python $C/gen_loop.py $D/eval_accounts.jsonl $O/r2/eval_b_$arm.jsonl --model_dir $M/merged1_$arm \
     --models r2_${arm}_s1=$A/r2_${arm}_s1 --levels forceful --n 1 --seed 0 > $O/r2/eval_b_$arm.log 2>&1 || { say "EVAL_FAILED $arm"; exit 1; }
done
cat $O/r2/eval_b_external.jsonl $O/r2/eval_b_self.jsonl > $O/r2/eval_b.jsonl
nohup bash $C/judge_stage.sh $O/r2/eval_b.jsonl $D/eval_accounts.jsonl $O/r2/judge_b sonnet gpt > /dev/null 2>&1 &
say "r2 eval B drafted ($(wc -l < $O/r2/eval_b.jsonl) rows), judges launched"
python $C/self_score_loop.py $O/r0/r0_drafts.jsonl $D/eval_accounts.jsonl $M/merged0 \
   r1_random_s0=$A/r1_random_s0:$O/diag/self_r1_random_s0.jsonl > $O/diag/diag_b.log 2>&1 || say DIAG_B_FAILED
say RUN_R2B_END
