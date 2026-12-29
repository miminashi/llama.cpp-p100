#!/bin/bash
# qual.sh <tag>: all op tests against the base, KLD at c=512 (new and base tensor split) and at c=8192
cd ~/p100-opt; . ./g2env.sh; T=$1; S=$SECONDS
./ops14.sh; echo "ops $((SECONDS-S)) s"; ./ops14b.sh; echo "ops b $((SECONDS-S)) s"
cool(){ for i in $(seq 300); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 60 ] && break; sleep 2; done; }
K=results/kld/base-layer.kld; C="-ngl 99"
cool; ./kldx.sh $T-new step10 0,1,2,3 $K "$E0" $C -sm tensor -ub 512
cool; ./kldx.sh $T-base base 0,1,2,3 $K "" $C -sm tensor -ub 512
L="-c 8192 -b 8192 --chunks 2"; K8=results/kldx/ref8k.kld
[ -s $K8 ] || { cool; WRITE=1 ./kldx.sh ref8k base 2,3 $K8 "" $C -sm layer $L -ub 512; }
cool; ./kldx.sh $T-new8k step10 0,1,2,3 $K8 "$E0" $C -sm tensor $L -ub 1344
cool; ./kldx.sh $T-base8k base 0,1,2,3 $K8 "" $C -sm tensor $L -ub 512
echo "total $((SECONDS-S)) s"
