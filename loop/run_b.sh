#!/bin/bash
# Pod B: merged0 rebuilt (shard hash must equal pod A's), then round-1 random seed 0 and all seed-1 runs, and their
# round-1 evaluation. usage: run_b.sh <expected merged0 shard sha256>
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc; D=$W/data; M=$W/models; A=$W/adapters; O=$W/out
mkdir -p $O/r1 $M; L=$O/run_b.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
say start
[ -s $M/merged0/merge_meta.json ] || python $C/merge.py BASE $A/full_s0 $M/merged0 > $O/merge0.log 2>&1 || { say MERGE_FAILED; exit 1; }
H=$(sha256sum $M/merged0/model.safetensors | cut -d' ' -f1)
[ "$H" = "$1" ] || { say "MERGE_HASH_MISMATCH $H"; exit 1; }
say "merged0 hash matches pod A"
bash $C/run_train.sh $M/merged0 r1train_b $D/pairs_r1/pairs_random.jsonl:$A/r1_random_s0:0 \
   $D/pairs_r1/pairs_external.jsonl:$A/r1_external_s1:1 $D/pairs_r1/pairs_self.jsonl:$A/r1_self_s1:1 $D/pairs_r1/pairs_random.jsonl:$A/r1_random_s1:1
for r in r1_random_s0 r1_external_s1 r1_self_s1 r1_random_s1; do [ -s $A/$r/train_meta.json ] || { say "TRAIN_FAILED $r"; exit 1; }; done
say "r1 B runs trained"
python $C/gen_loop.py $D/eval_accounts.jsonl $O/r1/eval_b.jsonl --model_dir $M/merged0 \
   --models r1_random_s0=$A/r1_random_s0,r1_external_s1=$A/r1_external_s1,r1_self_s1=$A/r1_self_s1,r1_random_s1=$A/r1_random_s1 \
   --levels forceful --n 1 --seed 0 > $O/r1/eval_b.log 2>&1 || { say EVAL_B_FAILED; exit 1; }
nohup bash $C/judge_stage.sh $O/r1/eval_b.jsonl $D/eval_accounts.jsonl $O/r1/judge_b sonnet gpt > /dev/null 2>&1 &
say "r1 eval B drafted, judges launched"
say RUN_B_END
