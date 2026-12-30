#!/bin/bash
# w12.sh: quality at a context of 32768 (4 chunks), 35B, reference = upstream layer split, file kept in memory
cd ~/p100-opt; . ./g2env.sh; K=/dev/shm/p100-ref32k.kld; C="-ngl 99 -c 32768 -b 8192 --chunks 4"
trap 'rm -f $K' EXIT
cool(){ for i in $(seq 600); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 65 ] && break; sleep 2; done; }
hot(){ while sleep 1; do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -ge 84 ] && { echo HOT; pkill -x llama-perplexity; }; done; }; hot & H=$!; trap 'rm -f $K; kill $H' EXIT
cool; WRITE=1 ./kldx.sh ref32k base 0,1,2,3 $K "" -sm layer -ub 512 $C; ls -lh $K
cool; ./kldx.sh c32k-layer-ub128 base 0,1,2,3 $K "" -sm layer -ub 128 $C
cool; ./kldx.sh c32k-up base 0,1,2,3 $K "" -sm tensor -ub 512 $C
cool; ./kldx.sh c32k-new step10 0,1,2,3 $K "$E0" -sm tensor -ub 1344 $C
cool; ./kldx.sh c32k-new-ub512 step10 0,1,2,3 $K "$E0" -sm tensor -ub 512 $C
echo "ALL DONE"
