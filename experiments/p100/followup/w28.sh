#!/bin/bash
# w28.sh: 27B with MTP, confirmation: no MTP, 2 draft tokens, and upstream with 2 draft tokens, 3 rounds in rotated order, 8 questions per context, and one run with 1 draft token. Start at 55 C, at most 2 tries for a round
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w2[67]\.sh" >/dev/null; do sleep 3; done
O=w28; mkdir -p results/$O; export WAITN=900 STARTT=55 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; cat $MODEL > /dev/null
C="-sm tensor -c 131072 -ub 4096 -b 8192"; S="--spec-type draft-mtp --spec-draft-n-max"
one(){ local n=$1-r$2-t$3 B=f16warm E="$E0" X=""; case $1 in k0) ;; k*) X="$S ${1#k}";; u*) B=base E="X=0" X="$S ${1#u}";; esac
  ./g2srv.sh $O $n $B "$E" "$C $X" g2cli.py ${2}q4 g0,g32 2>&1 | grep -vE "^  |Traceback" | sed 's/ \*\* THROTTLED \*\*//'
  awk -F', ' -v n=$n '$5>20{c++;s+=$4;if($4<1150)l++} END{printf "%s clock mean %.0f below 1150 MHz %.2f%%%s\n",n,s/c,100*l/c,(s/c<1315||l>0.01*c)?" ** SLOW CLOCK **":""}' results/$O/$n.smi; }
for r in 0 1 2; do case $r in 0) L="u2 k2 k0";; 1) L="k0 u2 k2";; 2) L="k2 k0 u2";; esac
  for t in 1 2; do bad=0; for v in $L; do X=$(one $v $r $t); echo "$X"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r try $t"; break; } || echo "NOT CLEAN r$r try $t"; done; done
one k1 0 1; echo "ALL DONE"
