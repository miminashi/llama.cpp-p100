#!/bin/bash
# w38.sh: 40 minutes of real use per model with the final code and all the recommended settings (checkpoint tail, parallel state read, prompt cache, MTP)
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w38; export WAITN=900 PRE="taskset -c 0-9,11-19"
./g2srv.sh w38 m35 ckget "$E0 LLAMA_CKPT_TAIL=128" "$A0 --lazy-mode off -ub 1344 -b 2688" soak2.py 40 2>&1
MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf ./g2srv.sh w38 m27 ckget "$E0 LLAMA_CKPT_TAIL=128" "-sm tensor -c 131072 -ub 4096 -b 8192 --spec-type draft-mtp --spec-draft-n-max 2 --cache-ram 65536" soak2.py 40 2>&1
nvidia-smi -q | grep -iE "Xid|Double Bit|Retired|Pending" | sort | uniq -c | head; echo "ALL DONE"
