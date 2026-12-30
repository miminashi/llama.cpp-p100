#!/bin/bash
# w19.sh: quality of the current build (f16warm): 35B and 27B at c=512, 27B at c=8192 with -ub 4096
cd ~/p100-opt; . ./g2env.sh; while pgrep -xf "/bin/bash ./w18.sh" >/dev/null; do sleep 3; done
cool(){ for i in $(seq 300); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 65 ] && break; sleep 2; done; }
k(){ cool; ./kldx.sh "$@"; }
K=results/kld/base-layer.kld G=0,1,2,3
k v-base base $G $K "" -ngl 99 -sm tensor -ub 512
k v-new f16warm $G $K "$E0" -ngl 99 -sm tensor -ub 512
k v-newub3 f16warm $G $K "$E0" -ngl 99 -sm tensor -b 3 -ub 3
k v-new8k f16warm $G results/kldx/ref8k.kld "$E0" -ngl 99 -sm tensor -ub 1344 -c 8192 -b 8192 --chunks 2
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
k v-27up base $G results/kldx/ref27.kld "" -ngl 99 -sm tensor -ub 512
k v-27new f16warm $G results/kldx/ref27.kld "$E0 GGML_CUDA_F16_CACHE_MB=10000" -ngl 99 -sm tensor -ub 512
R=/dev/shm/w19-ref27-8k.kld C="-ngl 99 -c 8192 -b 8192 --chunks 4"
WRITE=1 k v-ref27-8k base $G $R "" $C -sm layer -ub 512
k v-27-8k-layer-ub128 base $G $R "" $C -sm layer -ub 128
k v-27-8k-up-ub512 base $G $R "" $C -sm tensor -ub 512
k v-27-8k-up-ub4096 base $G $R "" $C -sm tensor -ub 4096
k v-27-8k-new-ub4096 f16warm $G $R "$E0" $C -sm tensor -ub 4096
k v-27-8k-new-ub512 f16warm $G $R "$E0" $C -sm tensor -ub 512
rm -f $R; echo "ALL DONE"
