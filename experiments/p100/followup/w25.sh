#!/bin/bash
# w25.sh: 27B with its MTP head: no MTP, 2, 3 and 4 draft tokens on the current build, and upstream with 2, -ub 4096, one round with 8 questions per context
cd ~/p100-opt; . ./g2env.sh; while pgrep -xf "/bin/bash ./w2[34].sh" >/dev/null; do sleep 3; done
O=w25; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; cat $MODEL > /dev/null
C="-sm tensor -c 131072 -ub 4096 -b 8192"; S="--spec-type draft-mtp --spec-draft-n-max"
one(){ ./g2srv.sh $O $1 $2 "$3" "$C $4" g2cli.py ${R:-0}q4 g0,g32 2>&1; }
one k0 cktail "$E0" ""; for k in 2 3 4; do one k$k cktail "$E0" "$S $k"; done; one u2 base "X=0" "$S 2"
echo "ALL DONE"
