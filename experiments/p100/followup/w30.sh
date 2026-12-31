#!/bin/bash
# w30.sh: 35B chat API, temperature 0.7. First more upstream settings with layer split (short client, one run each), then 3 rounds of the recommended setting against the upstream setting with the fastest generation
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w2[6789]\.sh" >/dev/null; do sleep 3; done
O=w30; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"; T="-c 131072 --lazy-mode off"; M="--spec-type draft-mtp --spec-draft-n-max"
one(){ local n=$1; ./g2srv.sh $O $n $2 "$3" "$4" chatcli.py $5 $6 2>&1 | grep -vE "^  |Traceback" | sed 's/ \*\* THROTTLED \*\*//'
  awk -F', ' -v n=$n '$5>20{c++;s+=$4;if($4<1150)l++} END{printf "%s clock mean %.0f below 1150 MHz %.2f%%%s\n",n,s/c,100*l/c,(s/c<1315||l>0.01*c)?" ** SLOW CLOCK **":""}' results/$O/$n.smi; }
one l4k1 base X=0 "-sm layer $T -ub 1344 -b 2688 $M 1" 0 short
one l4k3 base X=0 "-sm layer $T -ub 1344 -b 2688 $M 3" 0 short
one l4ub4096 base X=0 "-sm layer $T -ub 4096 -b 8192 $M 2" 0 short
G=1,2,3 one l3k2 base X=0 "-sm layer $T -ub 1344 -b 2688 $M 2" 0 short
G=2,3 one t2k2 base X=0 "-sm tensor $T -ub 512 $M 2" 0 short
B=$(python3 -I - <<'P'
import json,glob
g=lambda f:(lambda v:1000*sum(t["predicted_n"] for t in v)/sum(t["predicted_ms"] for t in v))([x["t"] for x in json.load(open(f))])
C={"l4k2":"results/w26/ulayer.json"}; C.update({n:f"results/w30/{n}.json" for n in ("l4k1","l4k3","l4ub4096","l3k2","t2k2") if glob.glob(f"results/w30/{n}.json")}); print(max(C,key=lambda n:g(C[n])))
P
); echo "fastest upstream setting: $B"
case $B in l4k1) UA="-sm layer $T -ub 1344 -b 2688 $M 1";; l4k3) UA="-sm layer $T -ub 1344 -b 2688 $M 3";; l4ub4096) UA="-sm layer $T -ub 4096 -b 8192 $M 2";; t2k2) UA="-sm tensor $T -ub 512 $M 2"; UG=2,3;; l3k2) UA="-sm layer $T -ub 1344 -b 2688 $M 2"; UG=1,2,3;; *) UA="-sm layer $T -ub 1344 -b 2688 $M 2";; esac
for r in 0 1 2; do [ $r = 1 ] && L="up new" || L="new up"
  for t in 1 2; do bad=0; for v in $L; do case $v in new) X=$(one new-r$r-t$t f16warm "$E0" "-sm tensor $T -ub 1344 -b 2688 $M 2" $r full);; up) X=$(G=${UG:-0,1,2,3} one up-r$r-t$t base X=0 "$UA" $r full);; esac
    echo "$X"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r try $t"; break; } || echo "NOT CLEAN r$r try $t"; done; done; echo "ALL DONE"
