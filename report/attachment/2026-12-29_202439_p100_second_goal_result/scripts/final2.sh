#!/bin/bash
# final2.sh <outdir>: judged run of the final build: Qwen4 rounds, 27B rounds, 120k prompt
cd ~/p100-opt; . ./g2env.sh; O=$1; mkdir -p results/$O; md5sum step10/build/bin/*.so g2base/build/bin/*.so base/build/bin/*.so > results/$O/libs.md5
./judge2.sh $O step10 "-ub 1344 -b 2688"
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
for r in 0 1 2; do [ $((r%2)) = 0 ] && ORD="u n" || ORD="n u"
  for v in $ORD; do [ $v = u ] && B=base E="X=0" || { B=step10; E="$E0 GGML_CUDA_F16_CACHE_MB=10000"; }
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O 27$v-r$r $B 0,1,2,3 "$E" -sm tensor -p 512 -n 128 -r 3; done; done
unset MODEL; PRE="taskset -c 0-9,11-19" WAITN=900 ./g2srv.sh $O n-120k step10 "$E0" "$A0 -ub 1344 -b 2688" g2cli.py 0 pp120
echo "ALL DONE"
