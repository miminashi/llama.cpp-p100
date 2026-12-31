#!/bin/bash
# w34.sh: come back to an earlier text after other texts: default prompt cache in RAM (8 GiB) against --cache-ram 65536, recommended settings, 27B and 35B, 2 rounds in swapped order
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w(2[6789]|3[0123])\.sh" >/dev/null; do sleep 3; done
O=w34; mkdir -p results/$O; export WAITN=900 STARTT=55 PRE="taskset -c 0-9,11-19"; M27=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; cat $M27 > /dev/null
one(){ local n=$1$2-r$3 X=""; [ $2 = big ] && X="--cache-ram 65536"
  if [ $1 = d ]; then export MODEL=$M27; X="-sm tensor -c 131072 -ub 4096 -b 8192 --spec-type draft-mtp --spec-draft-n-max 2 $X"; else unset MODEL; X="$A0 --lazy-mode off -ub 1344 -b 2688 $X"; fi
  ./g2srv.sh $O $n ckget "$E0 LLAMA_CKPT_TAIL=128" "$X" swcli.py $3 2>&1 | grep -vE "^  |Traceback" | sed 's/ \*\* THROTTLED \*\*//'
  grep -c "making room for prompt cache" results/$O/$n.srv | sed "s/^/$n dropped entries: /"
  awk -F', ' -v n=$n '$5>20{c++;s+=$4;if($4<1150)l++} END{printf "%s clock mean %.0f below 1150 MHz %.2f%%%s\n",n,s/c,100*l/c,(s/c<1315||l>0.01*c)?" ** SLOW CLOCK **":""}' results/$O/$n.smi; }
for r in 0 1; do for m in d m; do [ $r = 0 ] && L="def big" || L="big def"; for v in $L; do one $m $v $r; done; done; done; echo "ALL DONE"
