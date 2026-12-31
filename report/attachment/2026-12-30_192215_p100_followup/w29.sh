#!/bin/bash
# w29.sh: 35B waits, 3 rounds in rotated order: before (old read, no added checkpoint), new read, new read with LLAMA_CKPT_TAIL=128. At most 2 tries for a round
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w2[678]\.sh" >/dev/null; do sleep 3; done
O=w29; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
one(){ local n=$1-r$2-t$3 B=ckget T=0; case $1 in old) B=cktail;; tail) T=128;; esac
  ./g2srv.sh $O $n $B "$E0 LLAMA_CKPT_TAIL=$T" "$A0 --lazy-mode off -ub 1344 -b 2688" ckcli.py $2 2>&1 | grep -vE "^  |Traceback" | sed 's/ \*\* THROTTLED \*\*//'
  awk -F', ' -v n=$n '$5>20{c++;s+=$4;if($4<1150)l++} END{printf "%s clock mean %.0f below 1150 MHz %.2f%%%s\n",n,s/c,100*l/c,(s/c<1315||l>0.01*c)?" ** SLOW CLOCK **":""}' results/$O/$n.smi; }
for r in 0 1 2; do case $r in 0) L="tail new old";; 1) L="old tail new";; 2) L="new old tail";; esac
  for t in 1 2; do bad=0; for v in $L; do X=$(one $v $r $t); echo "$X"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r try $t"; break; } || echo "NOT CLEAN r$r try $t"; done; done; echo "ALL DONE"
