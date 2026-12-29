#!/bin/bash
# more2.sh <outdir>: extra tg128 rounds 3,4 and an extra 27B round 3 for the runs that were skipped as too hot
cd ~/p100-opt; . ./g2env.sh; O=$1; md5sum step10/build/bin/*.so g2base/build/bin/*.so base/build/bin/*.so | diff - results/$O/libs.md5 && echo "same binaries"
export WAITN=900
./fill.sh $O step10 "-ub 1344 -b 2688" "" "3 4"
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
for v in u n; do [ $v = u ] && B=base E="X=0" || { B=step10; E="$E0 GGML_CUDA_F16_CACHE_MB=10000"; }
  taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O 27$v-r3 $B 0,1,2,3 "$E" -sm tensor -p 512 -n 128 -r 3; done
echo "ALL DONE"
