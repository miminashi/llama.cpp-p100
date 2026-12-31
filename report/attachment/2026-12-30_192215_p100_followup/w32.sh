#!/bin/bash
# w32.sh: more upstream settings with MTP, one run each. 27B: tensor split on 3 and 2 GPUs (2 GPUs also with a smaller context, in case the full one does not fit). 35B chat API: tensor split on 2 GPUs with 1 and 3 draft tokens and a larger -ub, layer split on 2 GPUs
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w(2[6789]|3[01])\.sh" >/dev/null; do sleep 3; done
O=w32; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"; M="--spec-type draft-mtp --spec-draft-n-max"
one(){ local n=$1; shift; ./g2srv.sh $O $n base X=0 "$@" 2>&1 | grep -v Traceback | cut -c1-300 | sed 's/ \*\* THROTTLED \*\*//'
  awk -F', ' -v n=$n '$5>20{c++;s+=$4;if($4<1150)l++} END{if(c)printf "%s clock mean %.0f below 1150 MHz %.2f%%%s\n",n,s/c,100*l/c,(s/c<1315||l>0.01*c)?" ** SLOW CLOCK **":""}' results/$O/$n.smi; }
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf STARTT=55; cat $MODEL > /dev/null
G=1,2,3 one d3 "-sm tensor -c 131072 -ub 4096 -b 8192 $M 2" g2cli.py 0q4 g0,g32
G=2,3 one d2 "-sm tensor -c 131072 -ub 512 $M 2" g2cli.py 0q4 g0,g32
G=2,3 one d2c "-sm tensor -c 49152 -ub 512 $M 2" g2cli.py 0q4 g0,g32
unset MODEL STARTT; T="-c 131072 --lazy-mode off"
G=2,3 one t2k1 "-sm tensor $T -ub 512 $M 1" chatcli.py 0 short
G=2,3 one t2k3 "-sm tensor $T -ub 512 $M 3" chatcli.py 0 short
G=2,3 one t2ub1344 "-sm tensor $T -ub 1344 -b 2688 $M 2" chatcli.py 0 short
G=2,3 one l2k2 "-sm layer $T -ub 512 $M 2" chatcli.py 0 short
echo "ALL DONE"
