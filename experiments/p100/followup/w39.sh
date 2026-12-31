#!/bin/bash
# w39.sh: the same 3 questions with a build from before the MTP padding fix (cktail) and with the current one (ckget), 35B, recommended settings
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w39; export WAITN=900 PRE="taskset -c 0-9,11-19"
for b in cktail ckget; do ./g2srv.sh w39 $b $b "$E0 LLAMA_CKPT_TAIL=128" "$A0 --lazy-mode off -ub 1344 -b 2688" padt.py x 2>&1; done
python3 -c 'import json;a,b=[json.load(open(f"results/w39/{x}.json")) for x in ("cktail","ckget")];print("same texts:",sum(x==y for x,y in zip(a,b)),"of",len(a))'; echo "ALL DONE"
