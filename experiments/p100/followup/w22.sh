#!/bin/bash
# w22.sh: 35B MTP generation, the recommended setting (expert copies, -ub 1344) against no copies with -ub 4096, 3 alternating rounds, at most 2 tries for a pair, all tries stay in the log
cd ~/p100-opt; . ./g2env.sh; O=w22; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"; X1="${E0/LLAMA_SPLIT_EXPERTS=2/LLAMA_SPLIT_EXPERTS=1}"
one(){ case $1 in rec) E="$E0" U=1344;; nocopy) E="$X1" U=4096;; esac
  ./g2srv.sh $O $1-r$2-t$3 f16warm "$E" "$A0 --lazy-mode off -ub $U -b $((U*2))" g2cli.py $2 g0,g32,g64 2>&1; }
for r in 0 1 2; do [ $((r%2)) = 0 ] && L="rec nocopy" || L="nocopy rec"
  for t in 1 2; do bad=0; for v in $L; do X=$(one $v $r $t); echo "$X" | grep -vE "^  |Traceback"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r try $t"; break; } || echo "NOT CLEAN r$r try $t"; done; done
echo "ALL DONE"
