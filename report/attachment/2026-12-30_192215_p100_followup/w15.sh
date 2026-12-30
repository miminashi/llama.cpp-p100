#!/bin/bash
# w15.sh: 27B prompt speed by ubatch and size of the fp16 cache, 32k prompts, 1 round
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w15; export WAITN=900 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
for x in 8000:512 8000:1024 8000:2048 6000:1024 6000:2048 4000:2048 0:2048; do c=${x%:*} u=${x#*:}
  ./g2srv.sh w15 c$c-u$u f16warm "$E0 GGML_CUDA_F16_CACHE_MB=$c" "-sm tensor -c 131072 -ub $u -b $((u*2))" g2cli.py 0 pp32 2>&1 | grep -vE "CPU clock|^  |Traceback"; done
echo "ALL DONE"
