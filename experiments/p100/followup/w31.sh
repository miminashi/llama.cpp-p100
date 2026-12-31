#!/bin/bash
# w31.sh: 27B with MTP, upstream with layer split on 4, 3 and 2 GPUs, one run each: is there an upstream setting faster than tensor split (w28)?
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w(2[6789]|30)\.sh" >/dev/null; do sleep 3; done
O=w31; mkdir -p results/$O; export WAITN=900 STARTT=55 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; cat $MODEL > /dev/null
for g in 0,1,2,3 1,2,3 2,3; do n=l${#g}; G=$g ./g2srv.sh $O $n base X=0 "-sm layer -c 131072 -ub 1344 -b 2688 --spec-type draft-mtp --spec-draft-n-max 2" g2cli.py 0q4 g0,g32 2>&1; done; echo "ALL DONE"
