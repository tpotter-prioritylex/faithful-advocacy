#!/bin/bash
# Judge stage: task file, batch submission and collection with the retry rule (pilot/api_score.py, sprint judge.py).
# usage: judge_stage.sh <drafts.jsonl> <accounts.jsonl> <outdir> <judge> [<judge> ...]
# Writes <outdir>/tasks.jsonl, <judge>_meta.json, <judge>_batch.jsonl, scores_<judge>.jsonl (+ .summary.json).
set -u
export PYTHONUNBUFFERED=1
W=/workspace/loop; export SPRINT_CODE=$W/code
DR=$1; AC=$2; O=$3; shift 3
mkdir -p $O; L=$O/judge.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
cd $SPRINT_CODE
[ -s $O/tasks.jsonl ] || python $W/pilot/api_score.py tasks $DR $AC $O/tasks.jsonl >> $L 2>&1
for j in "$@"; do
  [ -s $O/${j}_meta.json ] || python judge.py submit $O/tasks.jsonl $j $O/${j}_meta.json >> $L 2>&1 || say "$j SUBMIT_FAILED"
done
say "submitted $*"
for j in "$@"; do
  ( python judge.py collect $O/${j}_meta.json $O/${j}_batch.jsonl --wait 43200 > $O/${j}_collect.log 2>&1 \
      && python $W/pilot/api_score.py retry $O/tasks.jsonl $O/${j}_batch.jsonl $j $O/scores_${j}.jsonl > $O/${j}_retry.log 2>&1 \
      && say "$j done" || say "$j NOT_DONE" ) &
done
wait
say JUDGE_END
