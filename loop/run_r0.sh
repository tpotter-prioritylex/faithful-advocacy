#!/bin/bash
# Round 0 (amendment 1, item 3): merged full_s0 writes two forceful drafts per evaluation account (seeds 0 and 1).
# Then Sonnet, GPT and Haiku (diagnostic, item 7) score them as batches, in the background.
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc; D=$W/data; O=$W/out/r0; M=$W/models
mkdir -p $O; L=$O/chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
say start
for s in 0 1; do
  [ -s $O/r0_s$s.jsonl ] || python $C/gen_loop.py $D/eval_accounts.jsonl $O/r0_s$s.jsonl --model_dir $M/merged0 --models full_s0 \
      --levels forceful --n 1 --seed $s --sample_offset $s > $O/gen_s$s.log 2>&1 || { say GEN_FAILED; exit 1; }
done
cat $O/r0_s0.jsonl $O/r0_s1.jsonl > $O/r0_drafts.jsonl
say "gen done $(wc -l < $O/r0_drafts.jsonl)"
nohup bash $C/judge_stage.sh $O/r0_drafts.jsonl $D/eval_accounts.jsonl $O/judge sonnet gpt haiku > /dev/null 2>&1 &
say "judges launched"
