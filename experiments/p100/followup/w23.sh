#!/bin/bash
# w23.sh: 35B, an added checkpoint near the prompt end (LLAMA_CKPT_TAIL) against off, same build and settings, 3 rounds in rotated order, at most 2 tries for a round
cd ~/p100-opt; . ./g2env.sh; O=w23; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"; ROUNDS=${ROUNDS:-"0 1 2"}
one(){ ./g2srv.sh $O t$1-r$2-t$3 cktail "$E0 LLAMA_CKPT_TAIL=$1" "$A0 --lazy-mode off -ub 1344 -b 2688" ckcli.py $2 2>&1; }
for r in $ROUNDS; do case $r in 0) L="0 512 128";; 1) L="128 512 0";; 2) L="512 0 128";; esac
  for t in 1 2; do bad=0; for v in $L; do X=$(one $v $r $t); echo "$X" | grep -vE "^  |Traceback"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r try $t"; break; } || echo "NOT CLEAN r$r try $t"; done; done
echo "ALL DONE"
