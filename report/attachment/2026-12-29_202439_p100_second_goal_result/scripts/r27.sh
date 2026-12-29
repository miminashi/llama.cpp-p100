#!/bin/bash
# r27.sh <outdir> <rounds>: alternating 27B rounds, upstream and the new build
cd ~/p100-opt; . ./g2env.sh; O=$1
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
for r in $2; do [ $((r%2)) = 0 ] && ORD="u n" || ORD="n u"
  for v in $ORD; do [ $v = u ] && B=base E="X=0" || { B=step10; E="$E0 GGML_CUDA_F16_CACHE_MB=10000"; }
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O 27$v-r$r $B 0,1,2,3 "$E" -sm tensor -p 512 -n 128 -r 3; done; done
