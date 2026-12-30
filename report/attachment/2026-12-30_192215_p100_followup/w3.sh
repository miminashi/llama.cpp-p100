#!/bin/bash
# w3.sh: 27B in llama-server, upstream and the final build with 8000 MB of fp16 weights, -c 131072, 3 alternating rounds
cd ~/p100-opt; . ./g2env.sh; O=w3; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
cat $MODEL > /dev/null
for r in 0 1 2; do [ $((r%2)) = 0 ] && L="u n" || L="n u"
  for v in $L; do [ $v = u ] && B=base E="X=0" || { B=step10; E="$E0 GGML_CUDA_F16_CACHE_MB=8000"; }
    ./g2srv.sh $O 27$v-r$r $B "$E" "-sm tensor -c 131072" g2cli.py ${r}q2 pp32,g0,g32; done; done
echo "ALL DONE"
