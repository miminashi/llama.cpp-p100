#!/bin/bash
# w26.sh: 35B, chat API at temperature 0.7: which upstream setting is the fastest for one user, short client, one run each
cd ~/p100-opt; . ./g2env.sh; O=w26; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
M="--spec-type draft-mtp --spec-draft-n-max"; T="-sm tensor -c 131072 --lazy-mode off"
one(){ ./g2srv.sh $O $1 $2 "$3" "$4" chatcli.py 0 short 2>&1 | grep -vE "^  |CPU clock"; }
one new f16warm "$E0" "$T -ub 1344 -b 2688 $M 2"
one u512 base X=0 "$T -ub 512 $M 2"
one u1344 base X=0 "$T -ub 1344 -b 2688 $M 2"
one u1344s base NCCL_PROTO=Simple "$T -ub 1344 -b 2688 $M 2"
one u1344l base NCCL_PROTO=LL "$T -ub 1344 -b 2688 $M 2"
one ulayer base X=0 "-sm layer -c 131072 --lazy-mode off -ub 1344 -b 2688 $M 2"
one unomtp base X=0 "$T -ub 1344 -b 2688"
echo "ALL DONE"
