#!/bin/bash
# w40.sh: right answers from reused state? random documents, chats and dropped turns (soak3.py), recommended settings, 35B 20 minutes and 27B 30 minutes
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w40; export WAITN=900 PRE="taskset -c 0-9,11-19"
./g2srv.sh w40 m35 ckget "$E0 LLAMA_CKPT_TAIL=128" "$A0 --lazy-mode off -ub 1344 -b 2688" soak3.py 20 320000 2>&1
MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf ./g2srv.sh w40 m27 ckget "$E0 LLAMA_CKPT_TAIL=128" "-sm tensor -c 131072 -ub 4096 -b 8192 --spec-type draft-mtp --spec-draft-n-max 2 --cache-ram 65536" soak3.py 30 200000 2>&1
echo "ALL DONE"
