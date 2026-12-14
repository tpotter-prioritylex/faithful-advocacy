#!/bin/bash
# Train a list of runs sequentially. usage: run_train.sh <merged_dir> <logname> <pairs>:<out_dir>:<seed> [...]
set -u
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
W=/workspace/loop; export SPRINT_CODE=$W/code; C=$W/loopc
MD=$1; LN=$2; shift 2
L=$W/out/$LN.log; mkdir -p $W/out
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
for spec in "$@"; do
  IFS=: read P OUT SEED <<< "$spec"
  if [ -s $OUT/train_meta.json ]; then say "skip $OUT"; continue; fi
  say "train $OUT seed $SEED"
  python $C/train_dpo_loop.py $P $OUT --base_dir $MD --seed $SEED > $OUT.log 2>&1 && say "done $OUT" || say "FAILED $OUT"
done
say TRAIN_END
