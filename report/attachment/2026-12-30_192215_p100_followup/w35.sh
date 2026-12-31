#!/bin/bash
# w35.sh: 27B chat API, temperature 0.7, MTP on both sides. Upstream (tensor split over 4 GPUs, -ub 4096) with 1, 2 and 3 draft tokens, one short run each, then 3 rounds of the recommended setting against the fastest of them. Start at 55 C, at most 2 tries for a round
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w(2[6789]|3[01234])\.sh" >/dev/null; do sleep 3; done
O=w35; mkdir -p results/$O; export WAITN=900 STARTT=55 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; cat $MODEL > /dev/null
C="-sm tensor -c 131072 -ub 4096 -b 8192 --spec-type draft-mtp --spec-draft-n-max"
one(){ local n=$1; ./g2srv.sh $O $n $2 "$3" "$4" chatcli.py $5 $6 2>&1 | grep -vE "^  |Traceback" | sed 's/ \*\* THROTTLED \*\*//'
  awk -F', ' -v n=$n '$5>20{c++;s+=$4;if($4<1150)l++} END{printf "%s clock mean %.0f below 1150 MHz %.2f%%%s\n",n,s/c,100*l/c,(s/c<1315||l>0.01*c)?" ** SLOW CLOCK **":""}' results/$O/$n.smi; }
for k in 1 2 3; do one u$k base X=0 "$C $k" 0 short; done
K=$(python3 -I -c '
import json
g=lambda k:(lambda v:sum(t["predicted_n"] for t in v)/sum(t["predicted_ms"] for t in v))([x["t"] for x in json.load(open(f"results/w35/u{k}.json"))])
print(max((1,2,3),key=g))'); echo "fastest upstream draft: $K"
for r in 0 1 2; do [ $r = 1 ] && L="up new" || L="new up"
  for t in 1 2; do bad=0; for v in $L; do case $v in new) X=$(one new-r$r-t$t ckget "$E0 LLAMA_CKPT_TAIL=128" "$C 2 --cache-ram 65536" $r full);; up) X=$(one up-r$r-t$t base X=0 "$C ${K:-2}" $r full);; esac
    echo "$X"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r try $t"; break; } || echo "NOT CLEAN r$r try $t"; done; done; echo "ALL DONE"
