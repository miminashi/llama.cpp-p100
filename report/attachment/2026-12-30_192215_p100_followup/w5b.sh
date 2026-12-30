#!/bin/bash
# w5b.sh: 27B server, the pairs that were throttled or missing in w4 (2 generation pairs, 1 prompt pair)
cd ~/p100-opt; . ./g2env.sh; O=w5; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
cat $MODEL > /dev/null
one(){ [ $1 = u ] && B=base E="X=0" || { B=step10; E="$E0 GGML_CUDA_F16_CACHE_MB=8000"; }; ./g2srv.sh $O 27$1-r$2-${3//,/} $B "$E" "-sm tensor -c 131072" g2cli.py $2q2 $3 2>&1 | grep -vE "^  |Traceback|CPU clock"; }
[ -n "$REST" ] || { one n 1 g0,g32; one u 1 g0,g32; }; one u 2 pp32; one n 2 pp32; one u 2 g0,g32; one n 2 g0,g32
echo "ALL DONE"
